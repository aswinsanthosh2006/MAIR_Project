"""
FBCNN Blind Color JPEG Artifact Removal Expert
==============================================
Automatically estimates and removes JPEG blocking/ringing artifacts across
quality factors Q=10..90 in RGB space (fixes the over-smoothing penalty of
fixed Q=10 grayscale SwinIR on Q=15..40 images).
"""

import importlib.util
import os
import sys
import threading
import time
import cv2
import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_P3_DIR = os.path.join(_ROOT, "models", "phase3_weights")
_MODEL_PATH = os.path.join(_P3_DIR, "fbcnn_color.pth")

_CACHE = None
_LOCK = threading.Lock()


def _load_fbcnn():
    global _CACHE
    with _LOCK:
        if _CACHE is not None:
            return _CACHE
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(f"FBCNN weights missing: {_MODEL_PATH}")
        if _P3_DIR not in sys.path:
            sys.path.insert(0, _P3_DIR)
        spec = importlib.util.spec_from_file_location("network_fbcnn", os.path.join(_P3_DIR, "network_fbcnn.py"))
        mod = importlib.util.module_from_spec(spec)
        # Ensure relative import `.basicblock` resolves inside _P3_DIR
        mod.__package__ = ""
        code = open(os.path.join(_P3_DIR, "network_fbcnn.py"), "r", encoding="utf-8").read()
        code = code.replace("from . import basicblock", "import basicblock")
        code = code.replace("import models.basicblock as B", "import basicblock as B")
        exec(compile(code, os.path.join(_P3_DIR, "network_fbcnn.py"), "exec"), mod.__dict__)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = mod.FBCNN(in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode="R", downsample_mode="strideconv", upsample_mode="convtranspose")
        state = torch.load(_MODEL_PATH, map_location=device, weights_only=False)
        model.load_state_dict(state, strict=True)
        model.eval().to(device)
        _CACHE = (model, device)
        return _CACHE


def restore_fbcnn_jpeg(input_path: str) -> str | None:
    t0 = time.time()
    img_bgr = cv2.imread(input_path)
    if img_bgr is None:
        return None
    try:
        model, device = _load_fbcnn()
    except Exception as e:
        print(f"[FBCNN] Load failed: {e}")
        return None

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    _, _, h, w = inp.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h or pad_w:
        inp = torch.nn.functional.pad(inp, (0, pad_w, 0, pad_h), mode="reflect")

    with torch.no_grad():
        try:
            out, qf = model(inp)
        except RuntimeError:
            torch.cuda.empty_cache()
            # CPU fallback for gigantic images
            model_cpu = model.cpu()
            out, qf = model_cpu(inp.cpu())
            model.to(device)

    out = out[:, :, :h, :w].squeeze(0).float().cpu().nan_to_num_(0.0).clamp_(0, 1).numpy()
    out_bgr = cv2.cvtColor((np.transpose(out, (1, 2, 0)) * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)

    out_dir = os.path.join("outputs", "jpeg")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(out_dir, f"{stem}_fbcnn.png")
    cv2.imwrite(out_path, out_bgr)
    q_est = float(qf.mean().item()) * 100.0 if qf is not None else -1.0
    print(f"[FBCNN] {os.path.basename(input_path)} -> {out_path} (est Q~{q_est:.1f}, {time.time() - t0:.2f}s)")
    return out_path
