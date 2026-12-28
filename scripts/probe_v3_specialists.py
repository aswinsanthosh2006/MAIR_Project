"""
Fast A/B Probe: Retinexformer (lowlight) & NAFNet-GoPro64 (deblur) + Flip-TTA
==============================================================================
Compares directly against our saved MAIR++-Max v2 outputs on dark & motion-blur
MiO100 combos (n=10/combo) before changing anything in the main pipeline.
"""

import os
import sys
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
import pandas as pd

from core.tool_registry import REGISTRY
from experts._specialists_v3_runner import run_nafnet_gopro, run_retinexformer
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr


def main():
    mio = Path(ROOT) / "datasets" / "MiO100"
    print("=== 1. LOW-LIGHT SPECIALISTS (Retinexformer vs Zero-DCE, after Stage 2) ===", flush=True)
    dark_cases = [
        ("A", "dark+noise", "restormer_denoise"),
        ("A", "motion blur+dark", "restormer_motion_deblur"),
        ("B", "rain+dark", "restormer_derain"),
        ("C", "dark+defocus blur+jpeg compression artifact", "fbcnn_jpeg"),
    ]
    dark_rows = []
    for g, c, s2 in dark_cases:
        fs = sorted((mio / f"Group {g}" / c).glob("*.png"))[:10]
        res = {"base": [], "zerodce": [], "rf_syn": [], "rf_real": [], "rf_fivek": []}
        for f in fs:
            gt = cv2.imread(str(mio / f.name))
            deg = cv2.imread(str(f))
            if gt is None or deg is None:
                continue
            _, p0 = compute_ssim_psnr(gt, deg)
            res["base"].append(p0)
            mid_p = REGISTRY[s2]["fn"](str(f))
            mid = cv2.imread(mid_p)
            zd_p = REGISTRY["zerodce_nn"]["fn"](mid_p)
            zd = cv2.imread(zd_p)
            for p_tmp in (mid_p, zd_p):
                if p_tmp and os.path.abspath(p_tmp) != os.path.abspath(str(f)) and os.path.exists(p_tmp):
                    try: os.remove(p_tmp)
                    except OSError: pass
            res["zerodce"].append(compute_ssim_psnr(gt, zd)[1])
            for k, v in (("rf_syn", "lol_v2_syn"), ("rf_real", "lol_v2_real"), ("rf_fivek", "fivek")):
                o = run_retinexformer(mid, variant=v, flip_tta=False)
                res[k].append(compute_ssim_psnr(gt, o)[1])
        line = f"G{g} {c[:32]:32s} | " + " | ".join(f"{k}:{np.mean(vs):5.2f}" for k, vs in res.items())
        print(line, flush=True)
        dark_rows.append({"group": g, "combo": c, **{k: float(np.mean(vs)) for k, vs in res.items()}})

    print("\n=== 2. DEBLUR SPECIALISTS (NAFNet-GoPro64 vs Restormer + Flip-TTA) ===", flush=True)
    deblur_cases = [
        ("A", "motion blur+dark", None),
        ("B", "motion blur+jpeg compression artifact", "fbcnn_jpeg"),
        ("C", "motion blur+defocus blur+noise", "restormer_denoise"),
    ]
    deb_rows = []
    for g, c, pre in deblur_cases:
        fs = sorted((mio / f"Group {g}" / c).glob("*.png"))[:10]
        res = {"base": [], "restormer": [], "nafnet": [], "nafnet_tta": [], "blend50": []}
        for f in fs:
            gt = cv2.imread(str(mio / f.name))
            deg = cv2.imread(str(f))
            if gt is None or deg is None:
                continue
            res["base"].append(compute_ssim_psnr(gt, deg)[1])
            if pre:
                mid_p = REGISTRY[pre]["fn"](str(f))
                mid = cv2.imread(mid_p)
            else:
                mid_p = str(f)
                mid = deg
            rm_p = REGISTRY["restormer_motion_deblur"]["fn"](mid_p)
            rm = cv2.imread(rm_p)
            if mid_p != str(f) and os.path.exists(mid_p):
                try: os.remove(mid_p)
                except OSError: pass
            if rm_p and os.path.exists(rm_p):
                try: os.remove(rm_p)
                except OSError: pass
            nf = run_nafnet_gopro(mid, flip_tta=False)
            nt = run_nafnet_gopro(mid, flip_tta=True)
            bl = np.clip(0.5 * rm.astype(np.float32) + 0.5 * nt.astype(np.float32), 0, 255).astype(np.uint8)
            res["restormer"].append(compute_ssim_psnr(gt, rm)[1])
            res["nafnet"].append(compute_ssim_psnr(gt, nf)[1])
            res["nafnet_tta"].append(compute_ssim_psnr(gt, nt)[1])
            res["blend50"].append(compute_ssim_psnr(gt, bl)[1])
        line = f"G{g} {c[:32]:32s} | " + " | ".join(f"{k}:{np.mean(vs):5.2f}" for k, vs in res.items())
        print(line, flush=True)
        deb_rows.append({"group": g, "combo": c, **{k: float(np.mean(vs)) for k, vs in res.items()}})

    pd.DataFrame(dark_rows).to_csv(os.path.join(ROOT, "results", "probe_retinexformer_dark.csv"), index=False)
    pd.DataFrame(deb_rows).to_csv(os.path.join(ROOT, "results", "probe_nafnet_deblur.csv"), index=False)
    print("\n[SAVED] probe_retinexformer_dark.csv & probe_nafnet_deblur.csv", flush=True)


if __name__ == "__main__":
    main()
