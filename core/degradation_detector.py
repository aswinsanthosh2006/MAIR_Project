import cv2
import numpy as np
import time

from core.dark_channel_prior import compute_haze_score

def _estimate_blur(gray):
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    # Boost sensitivity slightly
    score = max(0.0, 1.0 - (laplacian_var / 400.0))
    return round(min(1.0, score), 3)

def _estimate_sr_need(width, height):
    pixel_count = width * height
    reference = 200000.0
    if pixel_count > reference: return 0.0
    score = max(0.0, 1.0 - (pixel_count / reference))
    return round(min(0.75, score), 3)

def _estimate_lowlight(gray):
    brightness = float(np.mean(gray))
    score = max(0.0, 1.0 - (brightness / 80.0))
    return round(min(1.0, score), 3)

def _estimate_jpeg(gray):
    """Estimate 8x8 JPEG blocking artifacts across both horizontal and vertical axes."""
    gray_f = gray.astype(np.float32)

    def _axis_ratio(arr):
        n = arr.shape[1]
        col_indices = list(range(7, n - 1, 8))
        if len(col_indices) < 3:
            return 1.0
        next_cols = [c + 1 for c in col_indices]
        boundary_diffs = np.abs(arr[:, col_indices] - arr[:, next_cols])
        avg_boundary = float(np.mean(boundary_diffs))
        all_diffs = np.abs(np.diff(arr, axis=1))
        avg_all = float(np.mean(all_diffs)) + 1e-6
        return avg_boundary / avg_all

    ratio = 0.5 * (_axis_ratio(gray_f) + _axis_ratio(gray_f.T))
    # Clean / non-JPEG images sit tightly around ratio ~ 0.99-1.02; JPEG Q<=20 exceeds 1.5-2.1.
    score = max(0.0, min(1.0, (ratio - 1.05) / 1.0))
    return round(score, 3)


def _estimate_noise(gray):
    """
    Estimate Gaussian/sensor noise using Immerkaer's robust 3x3 Laplacian operator.

    Unlike a 5x5 median residual (which conflates blur edges, JPEG blocks, and rain
    streaks with noise), Immerkaer's kernel cancels smooth regions and linear gradients
    so AWGN cleanly separates from non-noise degradations.
    """
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, kernel)
    sigma = float(
        np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2))
    )
    # Empirically: clean/blur/jpeg/haze/lowlight sit < 5.0; AWGN sigma=15..30 sits 13..22+.
    score = max(0.0, min(1.0, (sigma - 5.0) / 15.0))
    return round(score, 3)


def _estimate_haze_dcp(img_bgr: np.ndarray) -> float:
    base_score = compute_haze_score(img_bgr, patch_size=15)
    # Haze inherently reduces contrast and makes image look grey-ish
    # Penalize DCP score if the image has high local contrast
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if lap_var > 500:
        base_score *= 0.5  # Likely false positive (e.g. textured/noisy scene)
    return round(base_score, 3)


def _estimate_rain(gray: np.ndarray) -> float:
    """
    Estimate directional rain streaks using 4-orientation morphological top-hats.

    A single vertical (1x15) top-hat mistakes isotropic AWGN for rain=1.0 because
    high-frequency pixel noise raises every orientation equally. Measuring across
    0°, 90°, +45°, and -45° lets us gate by directional anisotropy so isotropic
    noise yields ~0.0 while true directional rain streaks retain high score.
    """
    k_size = 15
    kernels = [
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_size)),   # vertical
        cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, 1)),   # horizontal
        np.eye(k_size, dtype=np.uint8),                           # +45 deg diagonal
        np.fliplr(np.eye(k_size, dtype=np.uint8)),                # -45 deg diagonal
    ]
    responses = [float(np.mean(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k))) for k in kernels]
    hi = max(responses)
    lo = min(responses)
    aniso = (hi - lo) / (hi + 1e-6)

    # Streak magnitude above background texture/blur floor (blur/smoke/RESIDE sit < 5.0)
    strength = max(0.0, min(1.0, (hi - 6.0) / 18.0))
    # Directional anisotropy gate (isotropic AWGN sits at ~0.01-0.11 -> gated to 0.0)
    aniso_gate = max(0.0, min(1.0, (aniso - 0.12) / 0.10))
    score = strength * aniso_gate
    return round(score, 3)


def detect_degradation(image_path, verbose: bool = True):
    if verbose:
        print("\n===================================")
        print("     DEGRADATION DETECTOR ACTIVE")
        print("===================================\n")

    start_time = time.time()
    if verbose: print(f"[Detector] Loading image : {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        return {
            "primary": "sr", "confidence": 0.5,
            "scores": {
                "blur": 0.0, "sr": 0.5, "jpeg": 0.0,
                "denoise": 0.0, "lowlight": 0.0, "haze": 0.0, "rain": 0.0,
            },
            "image_size": None,
        }

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur_score     = _estimate_blur(gray)
    sr_score       = _estimate_sr_need(width, height)
    lowlight_score = _estimate_lowlight(gray)
    jpeg_score     = _estimate_jpeg(gray)
    denoise_score  = _estimate_noise(gray)
    haze_score     = _estimate_haze_dcp(image)
    rain_score     = _estimate_rain(gray)

    # ── Calibrate cross-signal interactions (preserve mixed degradations) ──
    # Do NOT zero out denoise_score on high rain_score: MiO100 / real-world images
    # frequently combine noise + rain. Only attenuate rain when another artifact
    # (8x8 JPEG grid lines or strong isotropic noise) explains the high-freq response.
    if jpeg_score > 0.30:
        rain_score *= 0.25
    if denoise_score > 0.70 and rain_score < 0.35:
        rain_score *= 0.25

    if haze_score > 0.35 and rain_score < 0.30:
        rain_score *= 0.5

    if lowlight_score > 0.40:
        blur_score *= 0.5
    if haze_score > 0.45:
        blur_score *= 0.5

    # Keep sr_score strictly tied to image resolution (< 200k px) so
    # multi-degradation low-res inputs (e.g., MiO100 blur+LR, rain+LR, haze+LR)
    # still receive super-resolution after denoise/deblur/scene cleanup.
    # Mildly suppress spurious JPEG ratio shifts under heavy noise or blur
    if denoise_score > 0.6:
        jpeg_score *= 0.5
    if blur_score > 0.6:
        jpeg_score *= 0.5

    scores = {
        "blur":     round(blur_score, 3),
        "sr":       round(sr_score, 3),
        "jpeg":     round(jpeg_score, 3),
        "denoise":  round(denoise_score, 3),
        "lowlight": round(lowlight_score, 3),
        "haze":     round(haze_score, 3),
        "rain":     round(rain_score, 3),
    }

    image_size = {"width": width, "height": height, "pixels": width * height}

    # Only return a degradation if confidence > 0.15, else it's 'none'
    primary    = max(scores, key=lambda k: scores[k])
    confidence = scores[primary]
    if confidence < 0.15:
        primary = "none"

    if verbose:
        print(f"[Detector] Blur Score     : {blur_score:.3f}")
        print(f"[Detector] SR Score       : {sr_score:.3f}")
        print(f"[Detector] JPEG Score     : {jpeg_score:.3f}")
        print(f"[Detector] Noise Score    : {denoise_score:.3f}")
        print(f"[Detector] Lowlight Score : {lowlight_score:.3f}")
        print(f"[Detector] Haze Score     : {haze_score:.3f}  [DCP]")
        print(f"[Detector] Rain Score     : {rain_score:.3f}  [morphological]")
        print(f"[Detector] ─────────────────────────────────────────")
        print(f"[Detector] Primary        : {primary}  (confidence: {confidence:.3f})")

    return {
        "primary":    primary,
        "confidence": round(confidence, 3),
        "scores":     scores,
        "image_size": image_size,
    }