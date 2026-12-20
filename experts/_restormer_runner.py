"""
Unified CUDA-Cached Restormer Runner (All Tasks)
================================================
Loads and caches pretrained Restormer specialist models in-process on GPU
(RTX 3050 6GB with safe tiling & fp32 numerical stability), sharing
`core/restormer_arch.py` across:
  - motion_deblur   (motion_deblurring.pth,                 WithBias)
  - defocus_deblur  (single_image_defocus_deblurring.pth,   WithBias)
  - blind_denoise   (gaussian_color_denoising_blind.pth,    BiasFree)
  - derain          (deraining.pth,                         WithBias)
"""

import os
import threading
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from core.restormer_arch import Restormer

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_P3_DIR = os.path.join(_ROOT, "models", "phase3_weights")

TASK_SPECS = {
    "motion_deblur": {
        "weights": os.path.join(_ROOT, "models", "Restormer", "Motion_Deblurring", "pretrained_models", "motion_deblurring.pth"),
        "layer_norm": "WithBias",
        "out_dir": os.path.join("outputs", "deblurred"),
        "suffix": "restormer_motion",
    },
    "defocus_deblur": {
        "weights": os.path.join(_P3_DIR, "single_image_defocus_deblurring.pth"),
        "layer_norm": "WithBias",
        "out_dir": os.path.join("outputs", "deblurred"),
        "suffix": "restormer_defocus",
    },
    "blind_denoise": {
        "weights": os.path.join(_P3_DIR, "gaussian_color_denoising_blind.pth"),
        "layer_norm": "BiasFree",
        "out_dir": os.path.join("outputs", "denoised"),
        "suffix": "restormer_denoise",
    },
    "derain": {
        "weights": os.path.join(_P3_DIR, "deraining.pth"),
        "layer_norm": "WithBias",
        "out_dir": os.path.join("outputs", "derained"),
        "suffix": "restormer_derain",
    },
}

_CACHE = {}
_LOCK = threading.Lock()
_PAD = 8


def _get_model(task: str):
    spec = TASK_SPECS[task]
    with _LOCK:
        if task in _CACHE:
            return _CACHE[task]
        if not os.path.exists(spec["weights"]):
            raise FileNotFoundError(f"Restormer weights missing for {task}: {spec['weights']}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = Restormer(
            inp_channels=3, out_channels=3, dim=48,
            num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
            heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
            bias=False, LayerNorm_type=spec["layer_norm"], dual_pixel_task=False,
        )
        ckpt = torch.load(spec["weights"], map_location=device, weights_only=False)
        state = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        model.eval().to(device)
        _CACHE[task] = (model, device)
        return model, device


def _tiled_forward(inp: torch.Tensor, model, tile: int = 384, overlap: int = 32) -> torch.Tensor:
    b, c, h, w = inp.shape
    if h <= tile and w <= tile:
        return model(inp)
    tile = min(tile, h, w)
    tile = max(_PAD, (tile // _PAD) * _PAD)
    stride = max(_PAD, ((tile - overlap) // _PAD) * _PAD)
    hs = list(range(0, h - tile, stride)) + [h - tile]
    ws = list(range(0, w - tile, stride)) + [w - tile]
    E = torch.zeros_like(inp)
    W = torch.zeros_like(inp)
    for y in hs:
        for x in ws:
            patch = inp[:, :, y:y + tile, x:x + tile]
            out = model(patch)
            E[:, :, y:y + tile, x:x + tile].add_(out)
            W[:, :, y:y + tile, x:x + tile].add_(1.0)
    return E.div_(W)


def restore_with_restormer(task: str, input_path: str, tile: int = 384) -> str | None:
    t0 = time.time()
    spec = TASK_SPECS[task]
    img_bgr = cv2.imread(input_path)
    if img_bgr is None:
        return None
    try:
        model, device = _get_model(task)
    except Exception as e:
        print(f"[Restormer:{task}] Load failed: {e}")
        return None

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    _, _, h, w = inp.shape
    H = ((h + _PAD - 1) // _PAD) * _PAD
    W = ((w + _PAD - 1) // _PAD) * _PAD
    pad_h, pad_w = H - h, W - w
    if pad_h or pad_w:
        inp = F.pad(inp, (0, pad_w, 0, pad_h), mode="reflect")

    with torch.no_grad():
        try:
            out = _tiled_forward(inp, model, tile=tile, overlap=32)
        except RuntimeError:
            torch.cuda.empty_cache()
            out = _tiled_forward(inp, model, tile=256, overlap=32)

    out = out[:, :, :h, :w].squeeze(0).float().cpu().nan_to_num_(0.0).clamp_(0, 1).numpy()
    out_bgr = cv2.cvtColor((np.transpose(out, (1, 2, 0)) * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)

    os.makedirs(spec["out_dir"], exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(spec["out_dir"], f"{stem}_{spec['suffix']}.png")
    cv2.imwrite(out_path, out_bgr)
    print(f"[Restormer:{task}] {os.path.basename(input_path)} -> {out_path} ({time.time() - t0:.2f}s)")
    return out_path


def restore_motion_deblur(input_path: str) -> str | None:
    return restore_with_restormer("motion_deblur", input_path)


def restore_defocus_deblur(input_path: str) -> str | None:
    return restore_with_restormer("defocus_deblur", input_path)


def restore_blind_denoise(input_path: str) -> str | None:
    return restore_with_restormer("blind_denoise", input_path)


def restore_derain(input_path: str) -> str | None:
    return restore_with_restormer("derain", input_path)
