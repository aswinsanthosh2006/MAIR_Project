"""
No-Reference & Full-Reference Perceptual Quality Suite (pyiqa)
===============================================================
Provides the exact metric suite used in MAIR (arXiv:2503.09403, IJCV 2026)
and AgenticIR (ICLR 2025):
  - Full-reference: DISTS (↓), LPIPS (↓) [plus PSNR ↑ / SSIM ↑]
  - No-reference:   MANIQA (↑), MUSIQ (↑), CLIP-IQA (↑), NIQE (↓), BRISQUE (↓)

All model weights are cached strictly inside `<project_root>/models/pyiqa_cache`
so no large files are written to C:/D: drives.
"""

import os
from typing import Dict, List, Optional

import cv2
import numpy as np


# Ensure caches stay on the project's drive (F:\Mair) before importing torch/pyiqa.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CACHE_ROOT = os.path.join(_PROJECT_ROOT, "models")
os.environ.setdefault("TORCH_HOME", os.path.join(_CACHE_ROOT, "torch_cache"))
os.environ.setdefault("HF_HOME", os.path.join(_CACHE_ROOT, "hf_cache"))
os.environ.setdefault("PYIQA_CACHE_DIR", os.path.join(_CACHE_ROOT, "pyiqa_cache"))
os.makedirs(os.environ["PYIQA_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["TORCH_HOME"], exist_ok=True)
os.makedirs(os.environ["HF_HOME"], exist_ok=True)


# Metric definitions: (pyiqa_name, lower_is_better, is_full_reference)
METRIC_SPECS = {
    "maniqa":   ("maniqa",  False, False),
    "musiq":    ("musiq",   False, False),
    "clipiqa":  ("clipiqa", False, False),
    "niqe":     ("niqe",    True,  False),
    "brisque":  ("brisque", True,  False),
    "dists":    ("dists",   True,  True),
    "lpips":    ("lpips",   True,  True),
}

DEFAULT_NR_METRICS = ("maniqa", "musiq", "clipiqa", "niqe")
DEFAULT_FR_METRICS = ("dists", "lpips")


class PerceptualMetricSuite:
    """Lazy-loading wrapper around pyiqa metrics pinned to project cache & GPU."""

    def __init__(self, device: Optional[str] = None):
        import torch
        import pyiqa

        self._torch = torch
        self._pyiqa = pyiqa
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._models: Dict[str, object] = {}

    def _get(self, metric_name: str):
        key = metric_name.lower()
        if key not in METRIC_SPECS:
            raise ValueError(f"Unknown metric '{metric_name}'. Available: {list(METRIC_SPECS)}")
        if key not in self._models:
            pyiqa_name, _, _ = METRIC_SPECS[key]
            # Try requested device; fall back to CPU cleanly if VRAM is tight.
            try:
                self._models[key] = self._pyiqa.create_metric(pyiqa_name, device=self.device)
            except Exception:
                self._models[key] = self._pyiqa.create_metric(pyiqa_name, device="cpu")
        return self._models[key]

    @staticmethod
    def _load_rgb_tensor(img_or_path, torch_mod, device):
        if isinstance(img_or_path, str):
            bgr = cv2.imread(img_or_path)
            if bgr is None:
                raise FileNotFoundError(f"Could not read image: {img_or_path}")
        else:
            bgr = img_or_path
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = torch_mod.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        return t.to(device)

    def score_one(
        self,
        metric_name: str,
        img_or_path,
        ref_or_path=None,
    ) -> Optional[float]:
        key = metric_name.lower()
        _, _, is_fr = METRIC_SPECS[key]
        try:
            model = self._get(key)
            model_dev = next(model.parameters()).device if hasattr(model, "parameters") and any(True for _ in model.parameters()) else self.device
            x = self._load_rgb_tensor(img_or_path, self._torch, model_dev)
            with self._torch.no_grad():
                if is_fr:
                    if ref_or_path is None:
                        raise ValueError(f"Reference image required for FR metric '{key}'")
                    y = self._load_rgb_tensor(ref_or_path, self._torch, model_dev)
                    if x.shape != y.shape:
                        x = self._torch.nn.functional.interpolate(
                            x, size=y.shape[-2:], mode="bilinear", align_corners=False
                        )
                    val = model(x, y)
                else:
                    val = model(x)
            return float(val.item())
        except Exception as e:
            print(f"[NR-IQA] Metric '{key}' failed: {e}")
            return None

    def evaluate_nr(
        self,
        img_or_path,
        metrics: List[str] | tuple = DEFAULT_NR_METRICS,
    ) -> Dict[str, Optional[float]]:
        return {m: self.score_one(m, img_or_path) for m in metrics}

    def evaluate_fr(
        self,
        restored_or_path,
        gt_or_path,
        metrics: List[str] | tuple = DEFAULT_FR_METRICS,
    ) -> Dict[str, Optional[float]]:
        return {m: self.score_one(m, restored_or_path, gt_or_path) for m in metrics}

    def nriqa_composite(self, img_or_path) -> Optional[float]:
        """
        Compute a single normalized no-reference quality score in [0, 1] (higher = better)
        suitable for Quality Gate & Reflection comparisons WITHOUT comparing against a
        degraded input image.

        Uses fast, well-calibrated NIQE + BRISQUE when heavy ViTs aren't preloaded,
        or MANIQA + MUSIQ + CLIP-IQA when explicitly requested via scheduler.
        """
        maniqa = self.score_one("maniqa", img_or_path)
        musiq = self.score_one("musiq", img_or_path)
        if maniqa is not None and musiq is not None:
            return float(np.clip(0.5 * maniqa + 0.5 * (musiq / 100.0), 0.0, 1.0))
        niqe = self.score_one("niqe", img_or_path)
        if niqe is not None:
            return float(np.clip(1.0 - (niqe / 15.0), 0.0, 1.0))
        return None


_SINGLETON_SUITE: Optional[PerceptualMetricSuite] = None


def get_metric_suite() -> PerceptualMetricSuite:
    global _SINGLETON_SUITE
    if _SINGLETON_SUITE is None:
        _SINGLETON_SUITE = PerceptualMetricSuite()
    return _SINGLETON_SUITE


def compute_nriqa_metrics(img_or_path, metrics=DEFAULT_NR_METRICS) -> Dict[str, Optional[float]]:
    return get_metric_suite().evaluate_nr(img_or_path, metrics=metrics)


def compute_fast_nr_quality(img_or_path) -> Optional[float]:
    """
    Fast classical no-reference quality proxy in [0, 1] (higher = better) using
    pyiqa's NIQE (no heavyweight ViT download required). Falls back to None if unavailable.
    """
    suite = get_metric_suite()
    niqe = suite.score_one("niqe", img_or_path)
    if niqe is None:
        return None
    # Typical NIQE: ~2.5-4.5 (sharp/natural), ~6-10 (degraded), ~12+ (heavily distorted/noisy)
    return round(float(np.clip(1.0 - (niqe / 15.0), 0.0, 1.0)), 4)
