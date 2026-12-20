"""
MiO100 Benchmark Evaluator (MAIR++-Edge / MAIR++-Full)
=======================================================
Evaluates MAIR++ directly on the official MiO100 benchmark (Groups A, B, C)
with the FULL metric suite from MAIR (arXiv:2503.09403, IJCV 2026):
  - Full-reference: PSNR ↑, SSIM ↑, LPIPS ↓, DISTS ↓
  - No-reference:   MANIQA ↑, MUSIQ ↑, CLIP-IQA ↑, NIQE ↓
  - Efficiency:     runtime_s, experts_used, rollback_count, invocations

Saves per-image CSV, per-combination CSV, and per-group summary CSV/JSON
inside `results/`.
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.no_ref_metrics import get_metric_suite
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr
from scheduler.scheduler import run_three_stage_scheduler


def eval_pair(deg_path: str, gt_path: str, suite, nr_metrics, fr_metrics, scheduler_kwargs: dict) -> dict:
    gt_img = cv2.imread(gt_path)
    deg_img = cv2.imread(deg_path)
    if gt_img is None or deg_img is None:
        return {}

    deg_eval_img = deg_img
    if deg_eval_img.shape != gt_img.shape:
        deg_eval_img = cv2.resize(deg_eval_img, (gt_img.shape[1], gt_img.shape[0]), interpolation=cv2.INTER_CUBIC)
    base_ssim, base_psnr = compute_ssim_psnr(gt_img, deg_eval_img)

    t0 = time.time()
    res = run_three_stage_scheduler(deg_path, verbose=False, **scheduler_kwargs)
    dt = time.time() - t0
    rest_path = res.get("output_path")

    rest_img = deg_eval_img
    actual_rest_path = deg_path
    if rest_path and os.path.exists(rest_path):
        loaded = cv2.imread(rest_path)
        if loaded is not None:
            actual_rest_path = rest_path
            rest_img = loaded
            if rest_img.shape != gt_img.shape:
                rest_img = cv2.resize(rest_img, (gt_img.shape[1], gt_img.shape[0]), interpolation=cv2.INTER_CUBIC)
    rest_ssim, rest_psnr = compute_ssim_psnr(gt_img, rest_img)

    row = {
        "file": os.path.basename(deg_path),
        "base_psnr": float(base_psnr),
        "rest_psnr": float(rest_psnr),
        "psnr_gain": float(rest_psnr - base_psnr),
        "base_ssim": float(base_ssim),
        "rest_ssim": float(rest_ssim),
        "ssim_gain": float(rest_ssim - base_ssim),
        "runtime_s": float(dt),
        "primary_detected": res.get("initial_detection", {}).get("primary", ""),
        "experts_used": "|".join(res.get("experts_used", [])),
        "rollback_count": int(res.get("rollback_count", 0)),
        "invocations": int(res.get("invocation_count", 0)),
    }

    # FR perceptual metrics (DISTS, LPIPS)
    for m in fr_metrics:
        row[f"base_{m}"] = suite.score_one(m, deg_eval_img, gt_img)
        row[f"rest_{m}"] = suite.score_one(m, rest_img, gt_img)

    # NR-IQA metrics (MANIQA, MUSIQ, CLIP-IQA, NIQE)
    for m in nr_metrics:
        row[f"base_{m}"] = suite.score_one(m, deg_eval_img)
        row[f"rest_{m}"] = suite.score_one(m, rest_img)

    # Clean up generated output image to keep SSD lean (unless disabled)
    if rest_path and rest_path != deg_path and os.path.exists(rest_path):
        try:
            os.remove(rest_path)
        except OSError:
            pass

    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mio-dir", default="datasets/MiO100")
    parser.add_argument("--deg-subdir", default="test", help="test (official), auto-falls back to mio-dir, or synthesized")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--tag", default="mairpp_edge")
    parser.add_argument("--groups", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--max-per-combo", type=int, default=0)
    parser.add_argument("--gate-mode", default="nriqa", choices=["reference", "nriqa"])
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--no-redetection", action="store_true")
    parser.add_argument("--no-quality-gate", action="store_true")
    parser.add_argument("--nr-metrics", nargs="*", default=["niqe", "maniqa", "musiq", "clipiqa"])
    parser.add_argument("--fr-metrics", nargs="*", default=["lpips", "dists"])
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    mio_dir = Path(args.mio_dir)
    hq_dir = mio_dir / "HQ"
    if not hq_dir.exists() or not any(hq_dir.glob("*.png")):
        hq_dir = mio_dir  # Official HQ.zip extracts 001.png..100.png directly into mio_dir
    deg_root = mio_dir / args.deg_subdir
    if not deg_root.exists():
        # Official test.zip extracts "Group A", "Group B", "Group C" directly into mio_dir
        if (mio_dir / "Group A").exists() or (mio_dir / "Group B").exists():
            deg_root = mio_dir
        else:
            raise FileNotFoundError(f"Degraded root not found: {deg_root}")

    suite = get_metric_suite()
    sched_kwargs = {
        "use_memory": not args.no_memory,
        "use_redetection": not args.no_redetection,
        "use_quality_gate": not args.no_quality_gate,
        "gate_mode": args.gate_mode,
    }

    all_rows = []
    # Support both official "Group A" and synthesized "Group_A" layouts
    for g in args.groups:
        g_dir = deg_root / f"Group {g}"
        if not g_dir.exists():
            g_dir = deg_root / f"Group_{g}"
        if not g_dir.exists():
            continue
        for comb_dir in sorted(p for p in g_dir.iterdir() if p.is_dir()):
            deg_files = sorted(glob.glob(str(comb_dir / "*.*")))
            if args.max_per_combo > 0:
                deg_files = deg_files[:args.max_per_combo]
            print(f"[Group {g}] {comb_dir.name} ({len(deg_files)} imgs)...")
            for dp in deg_files:
                stem = Path(dp).stem
                matches = list(hq_dir.glob(f"{stem}.*"))
                if not matches:
                    continue
                row = eval_pair(dp, str(matches[0]), suite, args.nr_metrics, args.fr_metrics, sched_kwargs)
                if not row:
                    continue
                row["group"] = g
                row["combo"] = comb_dir.name
                all_rows.append(row)

    if not all_rows:
        print("[WARN] No matching MiO100 pairs evaluated.")
        return

    df = pd.DataFrame(all_rows)
    per_img_path = os.path.join(args.results_dir, f"mio100_{args.tag}_per_image.csv")
    df.to_csv(per_img_path, index=False)

    num_cols = [c for c in df.columns if c.startswith(("base_", "rest_", "psnr_", "ssim_", "runtime_", "rollback_", "invoc"))]
    by_combo = df.groupby(["group", "combo"])[num_cols].mean().reset_index()
    by_group = df.groupby("group")[num_cols].mean().reset_index()
    overall = df[num_cols].mean().to_dict()
    overall["n_images"] = int(len(df))

    by_combo.to_csv(os.path.join(args.results_dir, f"mio100_{args.tag}_by_combo.csv"), index=False)
    by_group.to_csv(os.path.join(args.results_dir, f"mio100_{args.tag}_by_group.csv"), index=False)
    with open(os.path.join(args.results_dir, f"mio100_{args.tag}_summary.json"), "w") as f:
        json.dump({"tag": args.tag, "args": vars(args), "overall": overall}, f, indent=2)

    print("\n=== MiO100 SUMMARY ===")
    print(by_group[["group", "base_psnr", "rest_psnr", "psnr_gain", "base_ssim", "rest_ssim", "ssim_gain", "runtime_s"]].round(4))
    print(f"Overall n={len(df)} | PSNR {overall['base_psnr']:.2f} -> {overall['rest_psnr']:.2f} ({overall['psnr_gain']:+.2f} dB) | SSIM {overall['base_ssim']:.4f} -> {overall['rest_ssim']:.4f} ({overall['ssim_gain']:+.4f})")


if __name__ == "__main__":
    main()
