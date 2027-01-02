"""
Clinical Laparoscopic Desmoking Expert (Training-Free, Zero-Weight, Tint-Free)
=============================================================================
Dedicated clinical upgrade of Adaptive FDiff+DCP tuned for surgical smoke:
  1. Neutral-anchored atmospheric light (blends DCP estimate with its mean
     intensity) — eliminates cyan color casts on grey specular glints & tools.
  2. Stronger dark-channel transmission scaling suited to dense cautery smoke
     (adaptive omega/t_min with highlight protection).
  3. Homomorphic FFT veil attenuation + gentle LAB CLAHE local contrast.
  4. Weighted toward smoke removal (no hazy-residue bleed) + slight tissue
     chroma recovery while staying ~0.05s/frame on CPU at 256x256.
"""

import os
import time
import cv2
import numpy as np

from core.dark_channel_prior import (
    compute_dark_channel,
    estimate_atmospheric_light,
    estimate_transmission,
    refine_transmission,
    recover_scene_radiance,
)
from experts.adaptive_fdiff_expert import _adaptive_fdiff_image


def clinical_desmoke_v2(img_bgr: np.ndarray) -> np.ndarray:
    """Zero-training, tint-free, high-clarity laparoscopic smoke removal."""
    dark = compute_dark_channel(img_bgr, patch_size=15)
    haze_mean = float(np.mean(dark))

    # Neutral-anchored atmospheric light: avoids warm-tissue A causing cyan cast
    atm_raw = estimate_atmospheric_light(img_bgr, dark, top_fraction=0.002)
    atm_mean = float(np.mean(atm_raw))
    # Pull A strongly toward neutral white/grey (prevents pink/cyan shift on metal tools)
    atm = (0.25 * atm_raw + 0.75 * atm_mean).astype(np.float32)
    atm = np.clip(atm, 0.45, 0.98)

    # Stronger smoke removal proportional to measured dark-channel density
    omega = float(np.clip(0.82 + 0.14 * haze_mean, 0.84, 0.95))
    t_min = float(np.clip(0.18 - 0.05 * haze_mean, 0.13, 0.22))

    trans = estimate_transmission(img_bgr, atm, patch_size=15, omega=omega)
    trans = refine_transmission(img_bgr, trans)

    # Protect pure specular instrument glints from turning blue/grey
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    glint = np.clip((hsv[:, :, 1] < 38).astype(np.float32) * ((hsv[:, :, 2] - 185.0) / 55.0), 0.0, 1.0)
    trans = np.maximum(trans, 0.28 + 0.42 * glint)

    dcp_clean = recover_scene_radiance(img_bgr, atm, trans, t_min=t_min)
    fdiff = _adaptive_fdiff_image(dcp_clean)

    # Smooth luminance-preserving blend (favors crisp DCP-cleaned result, softens edges via FDiff)
    alpha = 0.72 * (1.0 - 0.45 * glint)
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (9, 9), 0)[..., None]
    out = alpha * dcp_clean.astype(np.float32) + (1.0 - alpha) * fdiff.astype(np.float32)
    out_u8 = np.clip(out, 0.0, 255.0).round().astype(np.uint8)

    # Mild LAB CLAHE for anatomical clarity + tissue chroma boost (matches clear distribution)
    lab = cv2.cvtColor(out_u8, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_cl = clahe.apply(lab[:, :, 0])
    lab[:, :, 0] = np.clip(0.55 * lab[:, :, 0].astype(np.float32) + 0.45 * l_cl.astype(np.float32), 0, 255).astype(np.uint8)
    # Restore natural surgical tissue saturation lost under smoke veil
    sat_gain = float(np.clip(1.08 + 0.22 * haze_mean, 1.08, 1.24))
    lab_f = lab.astype(np.float32)
    lab_f[:, :, 1] = np.clip((lab_f[:, :, 1] - 128.0) * sat_gain + 128.0, 0, 255)
    lab_f[:, :, 2] = np.clip((lab_f[:, :, 2] - 128.0) * sat_gain + 128.0, 0, 255)
    return cv2.cvtColor(lab_f.astype(np.uint8), cv2.COLOR_LAB2BGR)


def restore_clinical_desmoke_v2(input_path: str) -> str | None:
    t0 = time.time()
    img = cv2.imread(input_path)
    if img is None:
        return None
    out = clinical_desmoke_v2(img)
    out_dir = os.path.join("outputs", "dehazed")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(out_dir, f"{stem}_clinical_desmoke_v2.png")
    cv2.imwrite(out_path, out)
    print(f"[Clinical Desmoke v2] {os.path.basename(input_path)} -> {out_path} ({time.time() - t0:.2f}s)")
    return out_path
