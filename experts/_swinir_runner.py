"""
In-Process CUDA-Cached SwinIR Runner
====================================
Replaces the slow per-image `os.system("python main_test_swinir.py ...")`
subprocess in `jpeg_expert.py` and `sr_expert.py` (~78s/img -> ~0.3s/img).

Also fixes the legacy output-dir mismatch (`swinir_jpeg_car_q10` vs
`swinir_jpeg_car_jpeg10`) and preserves RGB color for `jpeg_car` (1-channel
model) by restoring the Y (luminance) channel in YCrCb space.
"""

import os
import sys
import threading
import cv2
import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SWINIR_DIR = os.path.join(_PROJECT_ROOT, "models", "SwinIR")
if not os.path.isdir(_SWINIR_DIR):
    _SWINIR_DIR = os.path.join(_PROJECT_ROOT, "models", "SwinIr")

_MODEL_CACHE = {}
_LOCK = threading.Lock()


def _import_swinir_net():
    if _SWINIR_DIR not in sys.path:
        sys.path.insert(0, _SWINIR_DIR)
    from models.network_swinir import SwinIR as Net
    return Net


def _get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_jpeg_model(model_path: str):
    key = ("jpeg_car", model_path)
    with _LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        Net = _import_swinir_net()
        device = _get_device()
        model = Net(
            upscale=1, in_chans=1, img_size=126, window_size=7,
            img_range=255.0, depths=[6, 6, 6, 6, 6, 6], embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2,
            upsampler="", resi_connection="1conv",
        )
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        state = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        model.eval().to(device)
        _MODEL_CACHE[key] = (model, device)
        return model, device


def _load_sr_model(model_path: str):
    key = ("real_sr_x4", model_path)
    with _LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        Net = _import_swinir_net()
        device = _get_device()
        model = Net(
            upscale=4, in_chans=3, img_size=64, window_size=8,
            img_range=1.0, depths=[6, 6, 6, 6, 6, 6], embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2,
            upsampler="nearest+conv", resi_connection="1conv",
        )
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        state = ckpt["params_ema"] if isinstance(ckpt, dict) and "params_ema" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        model.eval().to(device)
        _MODEL_CACHE[key] = (model, device)
        return model, device


def _tiled_forward(img_t: torch.Tensor, model, scale: int, tile: int, tile_overlap: int = 32) -> torch.Tensor:
    b, c, h, w = img_t.size()
    if tile is None or (h <= tile and w <= tile):
        return model(img_t)

    tile = min(tile, h, w)
    stride = max(1, tile - tile_overlap)
    h_idx_list = list(range(0, h - tile, stride)) + [h - tile]
    w_idx_list = list(range(0, w - tile, stride)) + [w - tile]
    E = torch.zeros(b, c, h * scale, w * scale, dtype=img_t.dtype, device=img_t.device)
    W = torch.zeros_like(E)
    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            in_patch = img_t[..., h_idx:h_idx + tile, w_idx:w_idx + tile]
            out_patch = model(in_patch)
            out_patch_mask = torch.ones_like(out_patch)
            E[..., h_idx * scale:(h_idx + tile) * scale, w_idx * scale:(w_idx + tile) * scale].add_(out_patch)
            W[..., h_idx * scale:(h_idx + tile) * scale, w_idx * scale:(w_idx + tile) * scale].add_(out_patch_mask)
    return E.div_(W)


def _pad_reflect(img_t: torch.Tensor, window_size: int):
    _, _, h_old, w_old = img_t.size()
    h_pad = ((h_old + window_size - 1) // window_size) * window_size - h_old
    w_pad = ((w_old + window_size - 1) // window_size) * window_size - w_old
    if h_pad > 0:
        img_t = torch.cat([img_t, torch.flip(img_t, [2])], 2)[:, :, :h_old + h_pad, :]
    if w_pad > 0:
        img_t = torch.cat([img_t, torch.flip(img_t, [3])], 3)[:, :, :, :w_old + w_pad]
    return img_t, h_old, w_old


def run_swinir_jpeg_car(img_bgr: np.ndarray, model_path: str, tile: int = 392) -> np.ndarray:
    """Restore JPEG artifacts on Y-channel using cached SwinIR-M JPEG-CAR q10."""
    model, device = _load_jpeg_model(model_path)
    window_size = 7
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32) / 255.0
    inp = torch.from_numpy(y).unsqueeze(0).unsqueeze(0).to(device)
    inp, h_old, w_old = _pad_reflect(inp, window_size)
    with torch.no_grad():
        ctx = torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else torch.no_grad()
        try:
            with ctx:
                out = _tiled_forward(inp, model, scale=1, tile=tile, tile_overlap=28)
        except RuntimeError:
            torch.cuda.empty_cache()
            with ctx:
                out = _tiled_forward(inp, model, scale=1, tile=224, tile_overlap=28)
    out = out[..., :h_old, :w_old].squeeze().float().cpu().clamp_(0, 1).numpy()
    ycrcb[:, :, 0] = (out * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _load_classical_sr_model(model_path: str):
    key = ("classical_sr_x4", model_path)
    with _LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        Net = _import_swinir_net()
        device = _get_device()
        model = Net(
            upscale=4, in_chans=3, img_size=64, window_size=8,
            img_range=1.0, depths=[6, 6, 6, 6, 6, 6], embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2,
            upsampler="pixelshuffle", resi_connection="1conv",
        )
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        state = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        model.eval().to(device)
        _MODEL_CACHE[key] = (model, device)
        return model, device


def run_swinir_real_sr_x4(img_bgr: np.ndarray, model_path: str, tile: int = 256) -> np.ndarray:
    """Upscale image 4x using cached SwinIR-M Real-SR GAN."""
    model, device = _load_sr_model(model_path)
    window_size = 8
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    inp, h_old, w_old = _pad_reflect(inp, window_size)
    with torch.no_grad():
        # Keep Real-SR GAN in fp32 to prevent fp16 NaN overflow in residual blocks
        try:
            out = _tiled_forward(inp, model, scale=4, tile=tile, tile_overlap=32)
        except RuntimeError:
            torch.cuda.empty_cache()
            out = _tiled_forward(inp, model, scale=4, tile=160, tile_overlap=32)
    out = out[..., :h_old * 4, :w_old * 4].squeeze(0).float().cpu().nan_to_num_(0.0).clamp_(0, 1).numpy()
    out_rgb = (np.transpose(out, (1, 2, 0)) * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def run_swinir_classical_sr_x4(img_bgr: np.ndarray, model_path: str, tile: int = 256) -> np.ndarray:
    """Upscale image 4x using cached SwinIR-M Classical DF2K (bicubic-matched, PSNR-optimal)."""
    model, device = _load_classical_sr_model(model_path)
    window_size = 8
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    inp, h_old, w_old = _pad_reflect(inp, window_size)
    with torch.no_grad():
        try:
            out = _tiled_forward(inp, model, scale=4, tile=tile, tile_overlap=32)
        except RuntimeError:
            torch.cuda.empty_cache()
            out = _tiled_forward(inp, model, scale=4, tile=160, tile_overlap=32)
    out = out[..., :h_old * 4, :w_old * 4].squeeze(0).float().cpu().nan_to_num_(0.0).clamp_(0, 1).numpy()
    out_rgb = (np.transpose(out, (1, 2, 0)) * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
