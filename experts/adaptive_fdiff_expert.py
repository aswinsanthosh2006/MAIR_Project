"""
Adaptive FDiff + DCP Fusion Dehazing / Desmoking Expert
=======================================================
Domain-specialized physics + frequency-domain restoration expert for
atmospheric haze (RESIDE) and surgical smoke (DeSmoke-LAP):

  1. Adaptive Frequency-Diffused Branch (Adaptive FDiff):
     - Separates log-luminance in 2D FFT into an adaptive low-frequency
       veil/illumination component L and high-frequency structure H, where
       the Gaussian cutoff sigma scales with scene dark-channel density.
     - Diffuses/suppresses spatially smooth smoke/haze veil in L while
       applying noise-gated enhancement on H (prevents amplifying AWGN).
     - Applies gentle chroma restoration in LAB space to recover tissue /
       albedo contrast lost under scattering.

  2. Adaptive DCP Branch:
     - Runs Dark Channel Prior with scene-adaptive haze preservation (omega)
       and sky/specular floor (t_min) to avoid over-darkening bright outdoor
       skies (fixes RESIDE-Outdoor regression).

  3. Spatially Adaptive Fusion:
     - Blends DCP and Adaptive FDiff via a smooth reliability map alpha(x)
       derived from local dark-channel density, local contrast, and bright-
       region protection (prevents over-enhancement halos).

Exposes:
  - `restore_adaptive_fdiff_only(input_path)`  (for ablation)
  - `restore_adaptive_fdiff_dcp(input_path)`   (fused expert)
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


def _estimate_noise_sigma(gray: np.ndarray) -> float:
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, k)
    return float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2)))


def _adaptive_fdiff_image(img_bgr: np.ndarray) -> np.ndarray:
    """
    Adaptive frequency-domain diffusion (homomorphic / Fourier veil suppression)
    with noise-gated high-frequency preservation and gentle LAB chroma recovery.
    """
    img_f = img_bgr.astype(np.float32) / 255.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dark = compute_dark_channel(img_bgr, patch_size=15)
    haze_mean = float(np.mean(dark))
    noise_sig = _estimate_noise_sigma(gray)

    # Convert to LAB so frequency filtering primarily cleans luminance veil
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0] / 255.0  # [0, 1]
    h, w = L.shape

    # Adaptive Gaussian frequency cutoff (smaller D0 for denser global smoke/veil)
    d0 = max(6.0, min(36.0, (0.08 - 0.04 * min(haze_mean, 1.0)) * min(h, w)))
    y, x = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    dist2 = (y - cy) ** 2 + (x - cx) ** 2
    low_mask = np.exp(-dist2 / (2.0 * d0 * d0)).astype(np.float32)
    high_mask = 1.0 - low_mask

    # Work in log domain for multiplicative scattering separation
    eps = 1e-3
    log_L = np.log(L + eps)
    fft_shift = np.fft.fftshift(np.fft.fft2(log_L))
    low_fft = fft_shift * low_mask
    high_fft = fft_shift * high_mask

    L_low = np.real(np.fft.ifft2(np.fft.ifftshift(low_fft)))
    L_high = np.real(np.fft.ifft2(np.fft.ifftshift(high_fft)))

    # Adaptive veil attenuation (low-freq gain) & noise-gated detail boost (high-freq gain)
    gamma_l = float(np.clip(0.92 - 0.25 * haze_mean, 0.70, 0.94))
    noise_atten = float(np.clip(1.0 - noise_sig / 22.0, 0.15, 1.0))
    gamma_h = 1.0 + (0.18 + 0.55 * haze_mean) * noise_atten

    # Keep global brightness anchored via adaptive mean restoration
    mean_low = float(np.mean(L_low))
    L_rec = np.exp(gamma_l * (L_low - mean_low) + mean_low + gamma_h * L_high) - eps
    # Gentle local contrast stretch (2-98 percentile blend, safe against clipping)
    p2, p98 = np.percentile(L_rec, [2.0, 98.0])
    if p98 - p2 > 0.05:
        L_stretch = np.clip((L_rec - p2) / (p98 - p2), 0.0, 1.0)
        stretch_w = float(np.clip(0.15 + 0.45 * haze_mean, 0.15, 0.55))
        L_out = (1.0 - stretch_w) * np.clip(L_rec, 0.0, 1.0) + stretch_w * L_stretch
    else:
        L_out = np.clip(L_rec, 0.0, 1.0)

    # Restore slight chroma saturation lost under scattering veil
    chroma_gain = float(np.clip(1.0 + 0.22 * haze_mean, 1.0, 1.18))
    lab[:, :, 0] = np.clip(L_out * 255.0, 0.0, 255.0)
    lab[:, :, 1] = np.clip((lab[:, :, 1] - 128.0) * chroma_gain + 128.0, 0.0, 255.0)
    lab[:, :, 2] = np.clip((lab[:, :, 2] - 128.0) * chroma_gain + 128.0, 0.0, 255.0)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _adaptive_dcp_image(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sky/contrast-safe Dark Channel Prior dehazing; returns (dehazed_bgr, dark_channel)."""
    dark = compute_dark_channel(img_bgr, patch_size=15)
    haze_mean = float(np.mean(dark))
    # Bright/sky fraction (outdoor images have large near-white low-saturation regions)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sky_frac = float(np.mean((hsv[:, :, 2] > 190) & (hsv[:, :, 1] < 55)))

    # Reduce aggressiveness when sky fraction is high to prevent outdoor over-darkening
    omega = float(np.clip(0.95 - 0.35 * sky_frac, 0.62, 0.92))
    t_min = float(np.clip(0.12 + 0.22 * sky_frac, 0.14, 0.34))

    atm = estimate_atmospheric_light(img_bgr, dark)
    trans = estimate_transmission(img_bgr, atm, patch_size=15, omega=omega)
    trans = refine_transmission(img_bgr, trans)
    # Softly raise transmission in sky/highlight regions
    if sky_frac > 0.15:
        trans = np.maximum(trans, 0.25 + 0.25 * (hsv[:, :, 2].astype(np.float32) / 255.0))
    dehazed = recover_scene_radiance(img_bgr, atm, trans, t_min=t_min)
    return dehazed, dark


def fuse_fdiff_dcp(img_bgr: np.ndarray) -> np.ndarray:
    """Spatially adaptive fusion of DCP dehazing and Adaptive FDiff."""
    fdiff_bgr = _adaptive_fdiff_image(img_bgr)
    dcp_bgr, dark = _adaptive_dcp_image(img_bgr)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lum = hsv[:, :, 2].astype(np.float32) / 255.0
    sat = hsv[:, :, 1].astype(np.float32) / 255.0

    # Smooth sky/specular guard: favor gentler FDiff in bright low-sat sky/specular glints
    sky_guard = np.clip((lum - 0.72) / 0.22, 0.0, 1.0) * np.clip((0.35 - sat) / 0.25, 0.0, 1.0)
    # Favor DCP where dark channel shows dense veil; favor FDiff on thin haze / sky / glints
    alpha_dcp = np.clip(0.35 + 0.65 * dark, 0.30, 0.78) * (1.0 - 0.65 * sky_guard)
    alpha_dcp = cv2.GaussianBlur(alpha_dcp.astype(np.float32), (15, 15), 0)[..., None]

    fused = alpha_dcp * dcp_bgr.astype(np.float32) + (1.0 - alpha_dcp) * fdiff_bgr.astype(np.float32)
    return np.clip(fused, 0.0, 255.0).round().astype(np.uint8)


def restore_adaptive_fdiff_only(input_path: str) -> str | None:
    t0 = time.time()
    img = cv2.imread(input_path)
    if img is None:
        return None
    out = _adaptive_fdiff_image(img)
    out_dir = os.path.join("outputs", "dehazed")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(out_dir, f"{stem}_fdiff.png")
    cv2.imwrite(out_path, out)
    print(f"[Adaptive FDiff] {os.path.basename(input_path)} -> {out_path} ({time.time() - t0:.2f}s)")
    return out_path


def restore_adaptive_fdiff_dcp(input_path: str) -> str | None:
    t0 = time.time()
    img = cv2.imread(input_path)
    if img is None:
        return None
    out = fuse_fdiff_dcp(img)
    out_dir = os.path.join("outputs", "dehazed")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(out_dir, f"{stem}_fdiff_dcp.png")
    cv2.imwrite(out_path, out)
    print(f"[Adaptive FDiff+DCP] {os.path.basename(input_path)} -> {out_path} ({time.time() - t0:.2f}s)")
    return out_path
