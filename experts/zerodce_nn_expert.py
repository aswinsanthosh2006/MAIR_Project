"""
Pretrained Zero-DCE Neural Low-Light Expert
===========================================
Uses the official pretrained Zero-DCE curve estimation CNN (Epoch99.pth,
Li et al. CVPR 2020) cached in-process on GPU (~0.02s/img).
"""

import os
import sys
import threading
import time
import cv2
import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_P3_DIR = os.path.join(_ROOT, "models", "phase3_weights")
_MODEL_PATH = os.path.join(_P3_DIR, "zerodce_epoch99.pth")
_ARCH_PATH = os.path.join(_P3_DIR, "zerodce_model.py")

_CACHE = None
_LOCK = threading.Lock()


def _load_zerodce():
    global _CACHE
    with _LOCK:
        if _CACHE is not None:
            return _CACHE
        if not os.path.exists(_MODEL_PATH) or not os.path.exists(_ARCH_PATH):
            raise FileNotFoundError(f"Zero-DCE files missing in {_P3_DIR}")
        ns = {}
        code = open(_ARCH_PATH, "r", encoding="utf-8").read()
        exec(compile(code, _ARCH_PATH, "exec"), ns)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = ns["enhance_net_nopool"]().to(device)
        state = torch.load(_MODEL_PATH, map_location=device, weights_only=False)
        model.load_state_dict(state, strict=True)
        model.eval()
        _CACHE = (model, device)
        return _CACHE


def restore_zerodce_nn(input_path: str) -> str | None:
    t0 = time.time()
    img_bgr = cv2.imread(input_path)
    if img_bgr is None:
        return None
    try:
        model, device = _load_zerodce()
    except Exception as e:
        print(f"[Zero-DCE-NN] Load failed: {e}")
        return None

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        _, enh, _ = model(inp)
    enh = enh.squeeze(0).float().cpu().nan_to_num_(0.0).clamp_(0, 1).numpy()
    out_bgr = cv2.cvtColor((np.transpose(enh, (1, 2, 0)) * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)

    # Exposure-adaptive blend: avoid over-brightening moderately dark inputs
    # (mild darkness needs gentler curve than extreme low-light).
    mean_in = float(np.mean(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)))
    if mean_in > 45.0:
        alpha = float(np.clip((85.0 - mean_in) / 40.0, 0.25, 1.0))
        out_bgr = np.clip(
            alpha * out_bgr.astype(np.float32) + (1.0 - alpha) * img_bgr.astype(np.float32),
            0.0, 255.0,
        ).round().astype(np.uint8)

    out_dir = os.path.join("outputs", "lowlight")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(out_dir, f"{stem}_zerodce_nn.png")
    cv2.imwrite(out_path, out_bgr)
    print(f"[Zero-DCE-NN] {os.path.basename(input_path)} -> {out_path} ({time.time() - t0:.2f}s)")
    return out_path
