"""
Learned Multi-Label Degradation Router (MobileNetV3-Small + Physics Hints)
==========================================================================
Drop-in high-accuracy multi-label detector for MAIR++-Full predicting all
8 degradation probabilities simultaneously:
  [jpeg, denoise, motion_blur, defocus_blur, sr, rain, haze, lowlight]

Trained strictly on disjoint clean datasets + official MiO100 `train_split`
(zero overlap with MiO100 test Groups A/B/C).
"""

import os
import threading
import cv2
import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_WEIGHTS = os.path.join(_ROOT, "models", "learned_router", "router_mobilenetv3.pth")

_CACHE = None
_LOCK = threading.Lock()


def _load_router(weights_path: str = _DEFAULT_WEIGHTS):
    global _CACHE
    with _LOCK:
        if _CACHE is not None:
            return _CACHE
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Learned router weights not found: {weights_path}")
        from scripts.train_learned_router import MultiDegRouterNet, CLASSES
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        classes = ckpt.get("classes", CLASSES)
        model = MultiDegRouterNet(n_classes=len(classes), pretrained=False).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        _CACHE = (model, device, classes)
        return _CACHE


def predict_degradations(image_path: str, weights_path: str = _DEFAULT_WEIGHTS) -> dict:
    """Return structured 8-class degradation scores matching detector schema."""
    from scripts.train_learned_router import _img_to_tensor, _meta_features

    img = cv2.imread(image_path)
    if img is None:
        return {
            "primary": "none",
            "confidence": 0.0,
            "scores": {k: 0.0 for k in ("jpeg", "denoise", "motion_blur", "defocus_blur", "blur", "sr", "rain", "haze", "lowlight")},
            "image_size": None,
        }

    h, w = img.shape[:2]
    model, device, classes = _load_router(weights_path)
    x = _img_to_tensor(img, 256).unsqueeze(0).to(device)
    m = _meta_features(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(x, m)).squeeze(0).cpu().numpy()

    scores = {c: round(float(probs[i]), 4) for i, c in enumerate(classes)}
    # Physics guarantee: SR is strictly resolution-driven (never miss 1/4-res LR or trigger on >250k px!)
    if w * h < 160000:
        scores["sr"] = max(scores.get("sr", 0.0), 0.90)
    elif w * h > 250000:
        scores["sr"] = 0.0

    # Physics luminance guard: unconditional brightening on normal/moody scenes
    # (meanY >= 78) causes catastrophic -10 to -18 dB PSNR drops.
    mean_y = float(np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
    if mean_y >= 78.0:
        scores["lowlight"] = 0.0

    # Provide combined 'blur' key for backward compatibility
    scores["blur"] = round(max(scores.get("motion_blur", 0.0), scores.get("defocus_blur", 0.0)), 4)

    primary = max(scores, key=lambda k: scores[k] if k != "blur" else -1.0)
    conf = scores[primary]
    if conf < 0.35:
        primary = "none"

    return {
        "primary": primary,
        "confidence": round(conf, 4),
        "scores": scores,
        "image_size": {"width": w, "height": h, "pixels": w * h},
    }
