"""
Compute PIQE (pyiqa) and Fog Density Index (FADE proxy) across both strictly
held-out unpaired laparoscopic smoke test splits (matching DeSmoke-LAP protocol).

Note: `fade_proxy` is a transparent, training-free Python fog-density proxy
derived from dark channel, inverse RMS contrast, inverse colorfulness, and
inverse edge density (lower = less fog/smoke). It is explicitly labeled as a
proxy rather than MATLAB's original `fade.m`.
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(r"F:\Mair")
CACHE_ROOT = ROOT / "models"
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch_cache"))
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "hf_cache"))
os.environ.setdefault("PYIQA_CACHE_DIR", str(CACHE_ROOT / "pyiqa_cache"))
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

import cv2
import numpy as np
import pandas as pd
import torch
import pyiqa

from core.dark_channel_prior import (
    compute_dark_channel,
    estimate_atmospheric_light,
    estimate_transmission,
    refine_transmission,
    recover_scene_radiance,
)
from experts.adaptive_fdiff_expert import _adaptive_fdiff_image, fuse_fdiff_dcp
from experts.clinical_desmoke_expert import clinical_desmoke_v2
from experts.lap_desmoke_gan_expert import run_desmoke_gan
from experts._sota_aio_runner import run_moce_ir_cdd11

AUG_ROOT = Path(r"F:\Augumented Data set\Augumented Data set")
DSL_ROOT = ROOT / "datasets" / "DeSmoke-LAP dataset" / "Dataset"
AUG_CKPT = ROOT / "models" / "desmoke_gan" / "aug_desmoke_gan.pth"
DSL_CKPT = ROOT / "models" / "desmoke_gan" / "desmokelap_gan.pth"
OUT_RES = ROOT / "results"


def dcp_only(img_bgr):
    dc = compute_dark_channel(img_bgr, patch_size=15)
    atm = estimate_atmospheric_light(img_bgr, dc)
    t = estimate_transmission(img_bgr, atm, patch_size=15, omega=0.95)
    t = refine_transmission(img_bgr, t)
    return recover_scene_radiance(img_bgr, atm, t, t_min=0.1)


def fog_density_proxy(img_bgr: np.ndarray) -> float:
    """FADE-style referenceless fog density proxy (lower = clearer)."""
    f = img_bgr.astype(np.float32) / 255.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dc = float(np.mean(compute_dark_channel(img_bgr, patch_size=15)))
    # Inverse RMS contrast (higher fog -> lower std)
    rms_c = float(np.std(gray.astype(np.float32) / 255.0)) + 1e-4
    # Hasler-Susstrunk colorfulness
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    cf = np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2) + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    cf_n = float(cf) + 1e-4
    # Sobel edge density
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    ed = float(np.mean(np.sqrt(gx * gx + gy * gy) / 255.0)) + 1e-4
    # Combined dimensionless fog ratio (scaled like FADE ~ 0.2..2.5)
    return float((dc * 2.5 + 0.12 / rms_c) / (1.0 + 1.8 * cf_n + 4.0 * ed))


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    piqe = pyiqa.create_metric("piqe", device=device)

    def score_piqe(img_bgr):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            return float(piqe(t).item())

    splits = [
        ("Augumented_TEST (22500-24999)",
         [AUG_ROOT / "Aug_hazy_images" / f"{i}_img.png" for i in np.linspace(22500, 24999, 50, dtype=int)],
         [AUG_ROOT / "Aug_clear_images" / f"{i}_img.png" for i in np.linspace(22500, 24999, 50, dtype=int)]),
    ]
    dsl_h, dsl_c = [], []
    for case in ("TLH_16", "TLH_17"):
        hf = sorted((DSL_ROOT / case / "hazy").glob("*.png"))
        cf = sorted((DSL_ROOT / case / "clear").glob("*.png"))
        dsl_h.extend([hf[i] for i in np.linspace(0, len(hf) - 1, 25, dtype=int)])
        dsl_c.extend([cf[i] for i in np.linspace(0, len(cf) - 1, 25, dtype=int)])
    splits.append(("DeSmoke-LAP_UNSEEN (TLH_16,TLH_17)", dsl_h, dsl_c))

    rows = []
    for sname, hps, cps in splits:
        for hp, cp in zip(hps, cps):
            hz = cv2.resize(cv2.imread(str(hp)), (256, 256), interpolation=cv2.INTER_AREA)
            cl = cv2.resize(cv2.imread(str(cp)), (256, 256), interpolation=cv2.INTER_AREA)
            imgs = [
                ("Hazy Input", hz),
                ("DCP Only (C1)", dcp_only(hz)),
                ("Adaptive FDiff", _adaptive_fdiff_image(hz)),
                ("FDiff+DCP (C14)", fuse_fdiff_dcp(hz)),
                ("Clinical FDiff+DCP v2", clinical_desmoke_v2(hz)),
                ("MoCE-IR CDD11", run_moce_ir_cdd11(hz, tile=256)),
                ("DCP-CycleGAN (Aug)", run_desmoke_gan(hz, str(AUG_CKPT))),
                ("DCP-CycleGAN (DSL-FT)", run_desmoke_gan(hz, str(DSL_CKPT))),
                ("Clear Reference*", cl),
            ]
            for mn, im in imgs:
                rows.append({
                    "split": sname, "file": hp.name, "method": mn,
                    "piqe": score_piqe(im),
                    "fade_proxy": fog_density_proxy(im),
                })
        print(f"Finished {sname} ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_RES / "desmoke_c18_piqe_fade_per_image.csv", index=False)
    summ = df.groupby(["split", "method"])[["piqe", "fade_proxy"]].mean()
    summ.to_csv(OUT_RES / "desmoke_c18_piqe_fade_summary.csv")
    print(summ.round(3).to_string(), flush=True)
    print(f"DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
