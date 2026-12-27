"""
Fast Head-to-Head Probe: CVPR'25 MoCE-IR & NeurIPS'25 BioIR5D vs Router v2 on MiO100
====================================================================================
Tests single-pass all-in-one restoration across ALL 16 official MiO100 combos
to discover exactly which combos benefit most from MoCE-IR / BioIR5D inside MAIR++.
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

from experts._sota_aio_runner import run_bioir5d, run_moce_ir_aio5, run_moce_ir_cdd11
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr


def main():
    mio_dir = Path(ROOT) / "datasets" / "MiO100"
    rv2 = pd.read_csv(os.path.join(ROOT, "results", "mio100_phase3_router_v2_per_image.csv"))
    max_per_combo = 5

    models = [
        ("MoCE_CDD11", run_moce_ir_cdd11),
        ("MoCE_AIO5",  run_moce_ir_aio5),
        ("BioIR5D",    run_bioir5d),
    ]

    rows = []
    for g in ("A", "B", "C"):
        g_dir = mio_dir / f"Group {g}"
        for c_dir in sorted(p for p in g_dir.iterdir() if p.is_dir()):
            files = sorted(c_dir.glob("*.png"))[:max_per_combo]
            for dp in files:
                gp = mio_dir / dp.name
                if not gp.exists():
                    continue
                gt = cv2.imread(str(gp))
                deg = cv2.imread(str(dp))
                if gt is None or deg is None:
                    continue
                deg_eval = deg if deg.shape == gt.shape else cv2.resize(deg, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
                b_ssim, b_psnr = compute_ssim_psnr(gt, deg_eval)

                m = rv2[(rv2["group"] == g) & (rv2["combo"] == c_dir.name) & (rv2["file"] == dp.name)]
                if len(m):
                    rows.append({
                        "group": g, "combo": c_dir.name, "file": dp.name, "model": "Router_v2",
                        "base_psnr": float(b_psnr), "psnr": float(m.iloc[0]["rest_psnr"]),
                        "ssim": float(m.iloc[0]["rest_ssim"]), "time_s": float(m.iloc[0]["runtime_s"]),
                    })

                for mname, fn in models:
                    t0 = time.time()
                    out = fn(deg_eval, tile=256)
                    dt = time.time() - t0
                    if out.shape != gt.shape:
                        out = cv2.resize(out, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
                    s, p = compute_ssim_psnr(gt, out)
                    rows.append({
                        "group": g, "combo": c_dir.name, "file": dp.name, "model": mname,
                        "base_psnr": float(b_psnr), "psnr": float(p), "ssim": float(s), "time_s": float(dt),
                    })
            sub = pd.DataFrame([r for r in rows if r["group"] == g and r["combo"] == c_dir.name])
            msg = f"[G{g}] {c_dir.name:42s} | base={sub[sub.model=='Router_v2'].base_psnr.mean():5.2f}"
            for mn in ("Router_v2", "MoCE_CDD11", "MoCE_AIO5", "BioIR5D"):
                sm = sub[sub.model == mn]
                if len(sm):
                    msg += f" | {mn}:{sm.psnr.mean():5.2f}/{sm.ssim.mean():.3f}"
            print(msg, flush=True)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(ROOT, "results", "sota_aio_probe_mio100.csv")
    df.to_csv(out_csv, index=False)
    print("\n=== GROUP AVERAGES (n=5/combo) ===")
    grp = df.groupby(["group", "model"])[["psnr", "ssim", "time_s"]].mean().round(4)
    print(grp.to_string(), flush=True)


if __name__ == "__main__":
    main()
