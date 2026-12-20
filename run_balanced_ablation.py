import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scheduler.scheduler import run_three_stage_scheduler
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr

SUBSETS = ["BSD68_subset", "RESIDE_subset", "LIVE1_subset", "LOL_subset", "GoPro_subset"]


def eval_image(deg_path, gt_path, **scheduler_kwargs):
    gt_img = cv2.imread(gt_path)
    deg_img = cv2.imread(deg_path)
    if gt_img is None or deg_img is None:
        return None
    if deg_img.shape != gt_img.shape:
        deg_img = cv2.resize(deg_img, (gt_img.shape[1], gt_img.shape[0]))
    base_ssim, base_psnr = compute_ssim_psnr(gt_img, deg_img)

    result = run_three_stage_scheduler(deg_path, verbose=False, **scheduler_kwargs)
    rest_path = result.get("output_path")

    rest_ssim, rest_psnr = base_ssim, base_psnr
    if rest_path and os.path.exists(rest_path):
        rest_img = cv2.imread(rest_path)
        if rest_img is not None:
            if rest_img.shape != gt_img.shape:
                rest_img = cv2.resize(rest_img, (gt_img.shape[1], gt_img.shape[0]))
            rest_ssim, rest_psnr = compute_ssim_psnr(gt_img, rest_img)

    return {
        "file": os.path.basename(deg_path),
        "base_psnr": float(base_psnr),
        "rest_psnr": float(rest_psnr),
        "psnr_gain": float(rest_psnr - base_psnr),
        "base_ssim": float(base_ssim),
        "rest_ssim": float(rest_ssim),
        "ssim_gain": float(rest_ssim - base_ssim),
        "runtime_s": float(result.get("total_time_s", 0.0)),
        "rollback_count": int(result.get("rollback_count", 0)),
        "experts_used": "|".join(result.get("experts_used", [])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-root", default="datasets/academic_subsets")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--per-subset", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    images = []
    for subset in SUBSETS:
        deg_dir = os.path.join(args.datasets_root, subset, "degraded")
        gt_dir = os.path.join(args.datasets_root, subset, "ground_truth")
        if not os.path.exists(deg_dir):
            continue
        for f in sorted(glob.glob(os.path.join(deg_dir, "*.png")))[:args.per_subset]:
            gt_path = os.path.join(gt_dir, os.path.basename(f))
            if os.path.exists(gt_path):
                images.append((subset, f, gt_path))

    print(f"Loaded {len(images)} images for Balanced Ablation Study.")

    configs = [
        ("Full MAIR+ v2",      dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  disabled_experts=None)),
        ("- Quality Gate",     dict(use_memory=True,  use_quality_gate=False, use_redetection=True,  disabled_experts=None)),
        ("- Re-detection",     dict(use_memory=True,  use_quality_gate=True,  use_redetection=False, disabled_experts=None)),
        ("- CaseStore Memory", dict(use_memory=False, use_quality_gate=True,  use_redetection=True,  disabled_experts=None)),
        ("- DCP Expert",       dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  disabled_experts={"dcp_dehaze"})),
        ("- Wiener Expert",    dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  disabled_experts={"wiener_deblur"})),
        ("- NAFNet Expert",    dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  disabled_experts={"nafnet_lite_denoise"})),
    ]

    summary_rows = []
    per_image_rows = []

    for name, kwargs in configs:
        print(f"\n--- Running: {name} ---")
        rows = []
        for idx, (subset, deg_path, gt_path) in enumerate(images):
            r = eval_image(deg_path, gt_path, **kwargs)
            if r is None:
                continue
            r["config"] = name
            r["subset"] = subset
            rows.append(r)
            per_image_rows.append(r)

        avg_p = float(np.mean([r["psnr_gain"] for r in rows])) if rows else 0.0
        avg_s = float(np.mean([r["ssim_gain"] for r in rows])) if rows else 0.0
        rollbacks = sum(r["rollback_count"] for r in rows)
        print(f"Result: PSNR Gain = {avg_p:+.2f} dB, SSIM Gain = {avg_s:+.4f}, rollbacks={rollbacks}")
        summary_rows.append({
            "Configuration": name,
            "n": len(rows),
            "Base_PSNR": float(np.mean([r["base_psnr"] for r in rows])) if rows else 0.0,
            "Rest_PSNR": float(np.mean([r["rest_psnr"] for r in rows])) if rows else 0.0,
            "PSNR_Gain": avg_p,
            "Base_SSIM": float(np.mean([r["base_ssim"] for r in rows])) if rows else 0.0,
            "Rest_SSIM": float(np.mean([r["rest_ssim"] for r in rows])) if rows else 0.0,
            "SSIM_Gain": avg_s,
            "Rollbacks": rollbacks,
            "Avg_Time_s": float(np.mean([r["runtime_s"] for r in rows])) if rows else 0.0,
        })

    summary_rows.append({
        "Configuration": "Detector Only (no routing)",
        "n": len(images),
        "Base_PSNR": summary_rows[0]["Base_PSNR"] if summary_rows else 0.0,
        "Rest_PSNR": summary_rows[0]["Base_PSNR"] if summary_rows else 0.0,
        "PSNR_Gain": 0.0,
        "Base_SSIM": summary_rows[0]["Base_SSIM"] if summary_rows else 0.0,
        "Rest_SSIM": summary_rows[0]["Base_SSIM"] if summary_rows else 0.0,
        "SSIM_Gain": 0.0,
        "Rollbacks": 0,
        "Avg_Time_s": 0.0,
    })

    pd.DataFrame(summary_rows).to_csv(os.path.join(args.results_dir, "balanced_ablation_summary.csv"), index=False)
    pd.DataFrame(per_image_rows).to_csv(os.path.join(args.results_dir, "balanced_ablation_per_image.csv"), index=False)
    print(f"\nSaved to {args.results_dir}/balanced_ablation_summary.csv")


if __name__ == "__main__":
    main()
