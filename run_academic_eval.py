import os
import sys
import glob
import time
import argparse
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scheduler.scheduler import run_three_stage_scheduler
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr, compute_lpips

SUBSETS = ["BSD68_subset", "Set14_subset", "Kodak_subset", "LIVE1_subset"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-root", default="datasets/academic_subsets")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--max-per-subset", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    print("=" * 60)
    print("  MAIR+ v2 ACADEMIC SUBSET EVALUATION")
    print("=" * 60)

    summary_rows = []
    per_image_rows = []

    for subset in SUBSETS:
        sub_dir = os.path.join(args.datasets_root, subset)
        deg_dir = os.path.join(sub_dir, "degraded")
        gt_dir = os.path.join(sub_dir, "ground_truth")
        if not os.path.exists(deg_dir):
            print(f"Skipping {subset} (Not found)")
            continue

        images = sorted(glob.glob(os.path.join(deg_dir, "*.png")))
        if args.max_per_subset > 0:
            images = images[:args.max_per_subset]
        if not images:
            continue

        print(f"\nEvaluating {subset} ({len(images)} images)...")
        sub_rows = []

        for deg_path in images:
            basename = os.path.basename(deg_path)
            gt_path = os.path.join(gt_dir, basename)
            gt_img = cv2.imread(gt_path)
            deg_img = cv2.imread(deg_path)
            if gt_img is None or deg_img is None:
                continue
            if deg_img.shape != gt_img.shape:
                deg_img = cv2.resize(deg_img, (gt_img.shape[1], gt_img.shape[0]))

            try:
                base_ssim, base_psnr = compute_ssim_psnr(gt_img, deg_img)
            except Exception:
                continue
            base_lpips = compute_lpips(gt_path, deg_path)

            t0 = time.time()
            res = run_three_stage_scheduler(deg_path, verbose=False)
            dt = time.time() - t0
            rest_path = res.get("output_path")

            rest_ssim, rest_psnr, rest_lpips = base_ssim, base_psnr, base_lpips
            if rest_path and os.path.exists(rest_path):
                rest_img = cv2.imread(rest_path)
                if rest_img is not None:
                    if rest_img.shape != gt_img.shape:
                        rest_img = cv2.resize(rest_img, (gt_img.shape[1], gt_img.shape[0]))
                    rest_ssim, rest_psnr = compute_ssim_psnr(gt_img, rest_img)
                    rest_lpips = compute_lpips(gt_path, rest_path)

            row = {
                "Dataset": subset.replace("_subset", ""),
                "file": basename,
                "Base_PSNR": float(base_psnr),
                "Rest_PSNR": float(rest_psnr),
                "PSNR_Gain": float(rest_psnr - base_psnr),
                "Base_SSIM": float(base_ssim),
                "Rest_SSIM": float(rest_ssim),
                "SSIM_Gain": float(rest_ssim - base_ssim),
                "LPIPS_Deg": float(base_lpips) if base_lpips is not None else np.nan,
                "LPIPS_Rest": float(rest_lpips) if rest_lpips is not None else np.nan,
                "Runtime_s": float(dt),
                "Primary_Detected": res.get("initial_detection", {}).get("primary", ""),
                "Experts_Used": "|".join(res.get("experts_used", [])),
                "Rollbacks": int(res.get("rollback_count", 0)),
            }
            sub_rows.append(row)
            per_image_rows.append(row)

        if not sub_rows:
            continue

        df_sub = pd.DataFrame(sub_rows)
        summary = {
            "Dataset": subset.replace("_subset", ""),
            "Images": len(sub_rows),
            "Base_PSNR": round(float(df_sub["Base_PSNR"].mean()), 2),
            "Rest_PSNR": round(float(df_sub["Rest_PSNR"].mean()), 2),
            "PSNR_Gain": round(float(df_sub["PSNR_Gain"].mean()), 2),
            "PSNR_Gain_Std": round(float(df_sub["PSNR_Gain"].std(ddof=1)) if len(sub_rows) > 1 else 0.0, 2),
            "Base_SSIM": round(float(df_sub["Base_SSIM"].mean()), 4),
            "Rest_SSIM": round(float(df_sub["Rest_SSIM"].mean()), 4),
            "SSIM_Gain": round(float(df_sub["SSIM_Gain"].mean()), 4),
            "LPIPS_Deg": round(float(df_sub["LPIPS_Deg"].mean()), 4),
            "LPIPS_Rest": round(float(df_sub["LPIPS_Rest"].mean()), 4),
            "Avg_Time": round(float(df_sub["Runtime_s"].mean()), 2),
            "Total_Rollbacks": int(df_sub["Rollbacks"].sum()),
        }
        summary_rows.append(summary)
        print(f"  PSNR:  {summary['Base_PSNR']:.2f} -> {summary['Rest_PSNR']:.2f} (Gain: {summary['PSNR_Gain']:+.2f} dB)")
        print(f"  SSIM:  {summary['Base_SSIM']:.4f} -> {summary['Rest_SSIM']:.4f} (Gain: {summary['SSIM_Gain']:+.4f})")
        print(f"  LPIPS: {summary['LPIPS_Deg']:.4f} -> {summary['LPIPS_Rest']:.4f}")
        print(f"  Time:  {summary['Avg_Time']:.2f} s/img | Rollbacks: {summary['Total_Rollbacks']}")

    pd.DataFrame(summary_rows).to_csv(os.path.join(args.results_dir, "academic_benchmark_summary.csv"), index=False)
    pd.DataFrame(per_image_rows).to_csv(os.path.join(args.results_dir, "academic_benchmark_per_image.csv"), index=False)
    print(f"\nSaved to {args.results_dir}/academic_benchmark_summary.csv")


if __name__ == "__main__":
    main()
