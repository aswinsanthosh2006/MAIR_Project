import os
import sys
import cv2
import time
import glob
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scheduler.scheduler import run_three_stage_scheduler
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reside-base", default="datasets/RESIDE")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--max-per-subset", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    tmp_dir = os.path.join("outputs", "pipeline_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    summary_rows = []
    per_image_rows = []

    for subset in ["indoor", "outdoor"]:
        print("=" * 60)
        print(f"  EVALUATING RESIDE SOTS: {subset.upper()}")
        print("=" * 60)

        hazy_dir = os.path.join(args.reside_base, subset, "hazy")
        gt_dir = os.path.join(args.reside_base, subset, "ground_truth")
        hazy_images = sorted(glob.glob(os.path.join(hazy_dir, "*.*")))
        if args.max_per_subset > 0:
            hazy_images = hazy_images[:args.max_per_subset]
        if not hazy_images:
            print(f"[SKIP] No images found in {hazy_dir}")
            continue

        sub_rows = []
        for i, hazy_path in enumerate(hazy_images):
            filename = os.path.basename(hazy_path)
            base_id = filename.split("_")[0].split(".")[0]
            gt_path = os.path.join(gt_dir, f"{base_id}.png")
            if not os.path.exists(gt_path):
                gt_path = os.path.join(gt_dir, filename)
                if not os.path.exists(gt_path):
                    continue

            hazy_img = cv2.imread(hazy_path)
            gt_img = cv2.imread(gt_path)
            if hazy_img is None or gt_img is None:
                continue

            # NEVER overwrite raw dataset files on disk; resize via temp copy if needed.
            eval_input_path = hazy_path
            tmp_resized = None
            if hazy_img.shape != gt_img.shape:
                hazy_img = cv2.resize(hazy_img, (gt_img.shape[1], gt_img.shape[0]))
                tmp_resized = os.path.join(tmp_dir, f"reside_resized_{subset}_{i}.png")
                cv2.imwrite(tmp_resized, hazy_img)
                eval_input_path = tmp_resized

            base_ssim, base_psnr = compute_ssim_psnr(gt_img, hazy_img)

            t0 = time.time()
            res = run_three_stage_scheduler(eval_input_path, verbose=False)
            dt = time.time() - t0
            rest_path = res.get("output_path")

            rest_ssim, rest_psnr = base_ssim, base_psnr
            if rest_path and os.path.exists(rest_path):
                rest_img = cv2.imread(rest_path)
                if rest_img is not None:
                    if rest_img.shape != gt_img.shape:
                        rest_img = cv2.resize(rest_img, (gt_img.shape[1], gt_img.shape[0]))
                    rest_ssim, rest_psnr = compute_ssim_psnr(gt_img, rest_img)
                try:
                    os.remove(rest_path)
                except OSError:
                    pass
            if tmp_resized and os.path.exists(tmp_resized):
                try:
                    os.remove(tmp_resized)
                except OSError:
                    pass

            row = {
                "Subset": f"RESIDE_{subset.capitalize()}",
                "file": filename,
                "Base_PSNR": float(base_psnr),
                "Rest_PSNR": float(rest_psnr),
                "PSNR_Gain": float(rest_psnr - base_psnr),
                "Base_SSIM": float(base_ssim),
                "Rest_SSIM": float(rest_ssim),
                "SSIM_Gain": float(rest_ssim - base_ssim),
                "Runtime_s": float(dt),
                "Primary_Detected": res.get("initial_detection", {}).get("primary", ""),
                "Experts_Used": "|".join(res.get("experts_used", [])),
                "Rollbacks": int(res.get("rollback_count", 0)),
            }
            sub_rows.append(row)
            per_image_rows.append(row)

        if sub_rows:
            df_sub = pd.DataFrame(sub_rows)
            summary = {
                "Subset": f"RESIDE_{subset.capitalize()}",
                "Images": len(sub_rows),
                "Task": "Dehazing",
                "Base_PSNR": round(float(df_sub["Base_PSNR"].mean()), 2),
                "Rest_PSNR": round(float(df_sub["Rest_PSNR"].mean()), 2),
                "PSNR_Gain": round(float(df_sub["PSNR_Gain"].mean()), 2),
                "Base_SSIM": round(float(df_sub["Base_SSIM"].mean()), 4),
                "Rest_SSIM": round(float(df_sub["Rest_SSIM"].mean()), 4),
                "SSIM_Gain": round(float(df_sub["SSIM_Gain"].mean()), 4),
                "Avg_Time": round(float(df_sub["Runtime_s"].mean()), 3),
                "Total_Rollbacks": int(df_sub["Rollbacks"].sum()),
            }
            summary_rows.append(summary)
            print(f"  PSNR: {summary['Base_PSNR']:.2f} -> {summary['Rest_PSNR']:.2f} ({summary['PSNR_Gain']:+.2f} dB)")
            print(f"  SSIM: {summary['Base_SSIM']:.4f} -> {summary['Rest_SSIM']:.4f} ({summary['SSIM_Gain']:+.4f})")

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(os.path.join(args.results_dir, "reside_benchmark_summary.csv"), index=False)
        pd.DataFrame(per_image_rows).to_csv(os.path.join(args.results_dir, "reside_benchmark_per_image.csv"), index=False)
        print(f"Saved results to {args.results_dir}/reside_benchmark_summary.csv")


if __name__ == "__main__":
    main()
