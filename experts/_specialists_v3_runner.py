"""
CUDA-Cached Specialist Runners v3: Retinexformer + NAFNet-GoPro + Flip-TTA
==========================================================================
Zero-BasicSR-conflict standalone loaders for:
  - Retinexformer (LOL_v2_synthetic / LOL_v2_real / FiveK, ICCV 2023)
  - NAFNet-GoPro-width64 (ECCV 2022)
Plus optional 2x horizontal-flip geometric self-ensemble (flip_tta=True).
All weights stay strictly inside F:\\Mair\\models\\phase4_sota\\weights.
"""

import importlib.util
import os
import sys
import threading
import types
import cv2
import numpy as np
import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SOTA = os.path.join(_ROOT, "models", "phase4_sota")
_WDIR = os.path.join(_SOTA, "weights")

_CACHE = {}
_LOCK = threading.Lock()


def _import_file(mod_name: str, path: str):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pad_mult(x: torch.Tensor, mult: int):
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


def _tiled_infer(model, x: torch.Tensor, tile: int = 384, overlap: int = 32, mult: int = 16) -> torch.Tensor:
    b, c, h, w = x.shape
    if tile is None or (h <= tile and w <= tile):
        xp, oh, ow = _pad_mult(x, mult)
        return model(xp)[:, :, :oh, :ow]
    tile = max(mult, (min(tile, h, w) // mult) * mult)
    stride = max(mult, tile - overlap)
    h_idx = list(range(0, h - tile, stride)) + [h - tile]
    w_idx = list(range(0, w - tile, stride)) + [w - tile]
    wy = torch.hann_window(tile, periodic=False, device=x.device, dtype=torch.float32).clamp_min(1e-2)
    win = (wy[:, None] * wy[None, :]).view(1, 1, tile, tile)
    E = torch.zeros(b, c, h, w, dtype=torch.float32, device=x.device)
    W = torch.zeros(b, 1, h, w, dtype=torch.float32, device=x.device)
    for hi in h_idx:
        for wi in w_idx:
            out_p = model(x[:, :, hi:hi + tile, wi:wi + tile]).float()
            E[:, :, hi:hi + tile, wi:wi + tile].add_(out_p * win)
            W[:, :, hi:hi + tile, wi:wi + tile].add_(win)
    return E.div_(W)


def _run_bgr(img_bgr: np.ndarray, model, device, tile: int = 384, overlap: int = 32, mult: int = 16, flip_tta: bool = False) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        try:
            y = _tiled_infer(model, x, tile=tile, overlap=overlap, mult=mult)
            if flip_tta:
                xf = torch.flip(x, dims=[3])
                yf = torch.flip(_tiled_infer(model, xf, tile=tile, overlap=overlap, mult=mult), dims=[3])
                y = 0.5 * (y + yf)
        except RuntimeError:
            torch.cuda.empty_cache()
            y = _tiled_infer(model, x, tile=224, overlap=24, mult=mult)
            if flip_tta:
                xf = torch.flip(x, dims=[3])
                yf = torch.flip(_tiled_infer(model, xf, tile=224, overlap=24, mult=mult), dims=[3])
                y = 0.5 * (y + yf)
    out = y.squeeze(0).float().cpu().nan_to_num_(0.0).clamp_(0, 1).numpy()
    return cv2.cvtColor((np.transpose(out, (1, 2, 0)) * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def _load_retinexformer(variant: str):
    key = ("retinexformer", variant)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        arch_path = os.path.join(_SOTA, "Retinexformer", "basicsr", "models", "archs", "RetinexFormer_arch.py")
        mod = _import_file("rf_arch_mod", arch_path)
        wmap = {
            "lol_v2_syn": "LOL_v2_synthetic.pth",
            "lol_v2_real": "LOL_v2_real.pth",
            "fivek": "FiveK.pth",
        }
        wpath = os.path.join(_WDIR, wmap[variant])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = mod.RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
        ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
        sd = ckpt.get("params", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(sd, strict=True)
        model.eval().to(device)
        _CACHE[key] = (model, device)
        return model, device


def _load_nafnet_gopro():
    key = ("nafnet", "gopro64")
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        naf_root = os.path.join(_SOTA, "NAFNet")
        arch_dir = os.path.join(naf_root, "basicsr", "models", "archs")
        # Temporarily alias basicsr.* so arch_util & local_arch import without installing basicsr
        saved = {k: sys.modules.get(k) for k in ("basicsr", "basicsr.utils", "basicsr.models", "basicsr.models.archs", "basicsr.models.archs.arch_util", "basicsr.models.archs.local_arch")}
        b_pkg = types.ModuleType("basicsr")
        b_utils = types.ModuleType("basicsr.utils")
        b_utils.get_root_logger = lambda *a, **k: None
        b_models = types.ModuleType("basicsr.models")
        b_archs = types.ModuleType("basicsr.models.archs")
        b_archs.__path__ = [arch_dir]
        sys.modules["basicsr"] = b_pkg
        sys.modules["basicsr.utils"] = b_utils
        sys.modules["basicsr.models"] = b_models
        sys.modules["basicsr.models.archs"] = b_archs
        try:
            arch_util = _import_file("basicsr.models.archs.arch_util", os.path.join(arch_dir, "arch_util.py"))
            sys.modules["basicsr.models.archs.arch_util"] = arch_util
            local_arch = _import_file("basicsr.models.archs.local_arch", os.path.join(arch_dir, "local_arch.py"))
            sys.modules["basicsr.models.archs.local_arch"] = local_arch
            naf_mod = _import_file("nafnet_arch_isolated", os.path.join(arch_dir, "NAFNet_arch.py"))
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = naf_mod.NAFNetLocal(
            width=64, enc_blk_nums=[1, 1, 1, 28], middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1],
            train_size=(1, 3, 256, 256), fast_imp=False,
        )
        ckpt = torch.load(os.path.join(_WDIR, "NAFNet-GoPro-width64.pth"), map_location="cpu", weights_only=False)
        sd = ckpt.get("params", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(sd, strict=True)
        model.eval().to(device)
        _CACHE[key] = (model, device)
        return model, device


def run_retinexformer(img_bgr: np.ndarray, variant: str = "lol_v2_syn", flip_tta: bool = False) -> np.ndarray:
    model, device = _load_retinexformer(variant)
    return _run_bgr(img_bgr, model, device, tile=384, overlap=32, mult=4, flip_tta=flip_tta)


def run_nafnet_gopro(img_bgr: np.ndarray, flip_tta: bool = False) -> np.ndarray:
    model, device = _load_nafnet_gopro()
    return _run_bgr(img_bgr, model, device, tile=384, overlap=32, mult=16, flip_tta=flip_tta)
