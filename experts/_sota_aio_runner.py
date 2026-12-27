"""
In-Process CUDA-Cached All-in-One SOTA Runner (Zero-Lightning, 6GB-VRAM Safe)
============================================================================
Loads and caches pretrained single-GPU all-in-one restoration checkpoints:
  - MoCE-IR-S (CDD11 composite multi-degradation, CVPR 2025)
  - MoCE-IR   (AIO5 5-degradation MoE, CVPR 2025)
  - BioIR5D   (5-degradation bio-inspired IR, NeurIPS 2025)

All weights remain strictly inside F:\\Mair\\models\\phase4_sota\\weights.
"""

import os
import sys
import threading
import types
import cv2
import numpy as np
import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SOTA_ROOT = os.path.join(_ROOT, "models", "phase4_sota")
_WEIGHTS_DIR = os.path.join(_SOTA_ROOT, "weights")

_CACHE = {}
_LOCK = threading.Lock()


def _stub_fvcore():
    if "fvcore" not in sys.modules:
        m = types.ModuleType("fvcore")
        mnn = types.ModuleType("fvcore.nn")
        mnn.FlopCountAnalysis = None
        mnn.flop_count_table = None
        m.nn = mnn
        sys.modules["fvcore"] = m
        sys.modules["fvcore.nn"] = mnn


def _strip_net_prefix(ckpt):
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    out = {}
    for k, v in sd.items():
        if k.startswith("net."):
            out[k[4:]] = v
        elif k.startswith("module."):
            out[k[7:]] = v
        else:
            out[k] = v
    return out


def _pad_multiple(x: torch.Tensor, mult: int = 8):
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph > 0 or pw > 0:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


def _tiled_infer(model, x: torch.Tensor, tile: int = 256, overlap: int = 32, mult: int = 8) -> torch.Tensor:
    b, c, h, w = x.shape
    if tile is None or (h <= tile and w <= tile):
        xp, oh, ow = _pad_multiple(x, mult)
        y = model(xp)
        return y[:, :, :oh, :ow]

    tile = min(tile, h, w)
    tile = max(mult, (tile // mult) * mult)
    stride = max(mult, tile - overlap)
    h_idx = list(range(0, h - tile, stride)) + [h - tile]
    w_idx = list(range(0, w - tile, stride)) + [w - tile]

    # Smooth 2D cosine/hanning window avoids seam lines on tile borders
    wy = torch.hann_window(tile, periodic=False, device=x.device, dtype=torch.float32).clamp_min(1e-2)
    win = (wy[:, None] * wy[None, :]).view(1, 1, tile, tile)

    E = torch.zeros(b, c, h, w, dtype=torch.float32, device=x.device)
    W = torch.zeros(b, 1, h, w, dtype=torch.float32, device=x.device)
    for hi in h_idx:
        for wi in w_idx:
            patch = x[:, :, hi:hi + tile, wi:wi + tile]
            out_p = model(patch).float()
            E[:, :, hi:hi + tile, wi:wi + tile].add_(out_p * win)
            W[:, :, hi:hi + tile, wi:wi + tile].add_(win)
    return E.div_(W)


def _load_moce(variant: str):
    key = ("moce", variant)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        _stub_fvcore()
        moce_src = os.path.join(_SOTA_ROOT, "MoCE-IR", "src")
        if moce_src not in sys.path:
            sys.path.insert(0, moce_src)
        from net.moce_ir import MoCEIR

        if variant == "cdd11":
            dim = 32
            wpath = os.path.join(_WEIGHTS_DIR, "MoCE_IR_S_CDD11.ckpt")
        elif variant == "aio5":
            dim = 48
            wpath = os.path.join(_WEIGHTS_DIR, "MoCE_IR_AIO5.ckpt")
        else:
            raise ValueError(f"Unknown MoCE variant: {variant}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = MoCEIR(
            dim=dim,
            num_blocks=[4, 6, 6, 8],
            num_dec_blocks=[2, 4, 4],
            levels=4,
            heads=[1, 2, 4, 8],
            num_refinement_blocks=4,
            topk=1,
            num_experts=4,
            rank=2,
            with_complexity=True,
            depth_type="constant",
            stage_depth=[1, 1, 1],
            rank_type="spread",
            complexity_scale="max",
        )
        ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
        sd = _strip_net_prefix(ckpt)
        # Drop any non-model keys (e.g., loss buffers)
        model_keys = set(model.state_dict().keys())
        sd = {k: v for k, v in sd.items() if k in model_keys}
        model.load_state_dict(sd, strict=True)
        model.eval().to(device)
        _CACHE[key] = (model, device)
        return model, device


def _load_bioir5d():
    key = ("bioir", "5d")
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        bio_dir = os.path.join(_SOTA_ROOT, "BioIR", "All_in_One")
        if bio_dir not in sys.path:
            sys.path.insert(0, bio_dir)
        # Avoid colliding with MoCE-IR's `net` package
        import importlib.util
        spec = importlib.util.spec_from_file_location("bioir_model_mod", os.path.join(bio_dir, "net", "model.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = mod.BioIR()
        wpath = os.path.join(_WEIGHTS_DIR, "BioIR5D.ckpt")
        ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
        sd = _strip_net_prefix(ckpt)
        model_keys = set(model.state_dict().keys())
        sd = {k: v for k, v in sd.items() if k in model_keys}
        model.load_state_dict(sd, strict=True)
        model.eval().to(device)
        _CACHE[key] = (model, device)
        return model, device


def _run_model(img_bgr: np.ndarray, model, device, tile: int = 256, overlap: int = 32, mult: int = 8) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        try:
            y = _tiled_infer(model, x, tile=tile, overlap=overlap, mult=mult)
        except RuntimeError:
            torch.cuda.empty_cache()
            y = _tiled_infer(model, x, tile=160, overlap=24, mult=mult)
    out = y.squeeze(0).float().cpu().nan_to_num_(0.0).clamp_(0, 1).numpy()
    out_rgb = (np.transpose(out, (1, 2, 0)) * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def run_moce_ir_cdd11(img_bgr: np.ndarray, tile: int = 256) -> np.ndarray:
    model, device = _load_moce("cdd11")
    return _run_model(img_bgr, model, device, tile=tile, overlap=32, mult=8)


def run_moce_ir_aio5(img_bgr: np.ndarray, tile: int = 256) -> np.ndarray:
    model, device = _load_moce("aio5")
    return _run_model(img_bgr, model, device, tile=tile, overlap=32, mult=8)


def run_bioir5d(img_bgr: np.ndarray, tile: int = 256) -> np.ndarray:
    model, device = _load_bioir5d()
    return _run_model(img_bgr, model, device, tile=tile, overlap=32, mult=8)
