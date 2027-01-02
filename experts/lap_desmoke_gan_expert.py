"""
Learned Residual DCP-CycleGAN Laparoscopic Desmoking Expert (C18)
=================================================================
Fast, anatomy-preserving, single-pass GPU/CPU inference wrapper for the
trained Residual DCP-CycleGAN generator (`ResidualDesmokeGenerator`).

Weights stored strictly in `F:\\Mair\\models\\desmoke_gan\\`:
  - `aug_desmoke_gan.pth`        (trained on Augumented Data set 0..19999)
  - `desmokelap_gan.pth`         (fine-tuned on DeSmoke-LAP 8 train cases; TLH_16/17 held out)
"""

import os
import threading
import time
import cv2
import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_CKPT = os.path.join(_ROOT, "models", "desmoke_gan", "desmokelap_gan.pth")
_CACHE = {}
_LOCK = threading.Lock()


def _load_gen(ckpt_path: str):
    key = os.path.abspath(ckpt_path)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Desmoke GAN checkpoint not found: {ckpt_path}")
        from scripts.train_lap_desmoke_gan import ResidualDesmokeGenerator
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        gen = ResidualDesmokeGenerator(
            ngf=int(ckpt.get("ngf", 48)),
            n_blocks=int(ckpt.get("n_blocks", 6)),
        ).to(device)
        gen.load_state_dict(ckpt["G_H2C"], strict=True)
        gen.eval()
        _CACHE[key] = (gen, device)
        return _CACHE[key]


def run_desmoke_gan(img_bgr: np.ndarray, ckpt_path: str = _DEFAULT_CKPT) -> np.ndarray:
    """Apply Residual DCP-CycleGAN desmoking at native aspect ratio."""
    gen, device = _load_gen(ckpt_path)
    h, w = img_bgr.shape[:2]
    # Pad to multiple of 4 for clean stride-2 conv/deconv alignment
    ph = (4 - h % 4) % 4
    pw = (4 - w % 4) % 4
    inp = cv2.copyMakeBorder(img_bgr, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else img_bgr
    rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    t = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0).to(device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = gen(t)
    out_np = ((out.squeeze(0).float().cpu().numpy().transpose(1, 2, 0) + 1.0) * 127.5)
    out_bgr = cv2.cvtColor(np.clip(out_np, 0, 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    return out_bgr[:h, :w]


def restore_lap_desmoke_gan(input_path: str, ckpt_path: str = _DEFAULT_CKPT) -> str | None:
    t0 = time.time()
    img = cv2.imread(input_path)
    if img is None:
        return None
    out = run_desmoke_gan(img, ckpt_path=ckpt_path)
    out_dir = os.path.join("outputs", "dehazed")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(out_dir, f"{stem}_desmoke_gan.png")
    cv2.imwrite(out_path, out)
    print(f"[Lap-Desmoke GAN] {os.path.basename(input_path)} -> {out_path} ({time.time()-t0:.2f}s)")
    return out_path
