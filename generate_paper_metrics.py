import os
import sys
import glob
import time
import json
import argparse
import cv2
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scheduler.scheduler import run_three_stage_scheduler
from core.degradation_detector import detect_degradation
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr

DATASETS = {
    "GoPro_subset": "blur",
    "BSD68_subset": "noise",
    "LIVE1_subset": "jpeg",
    "LOL_subset": "lowlight",
    "RESIDE_subset": "haze",
}

ALL_PRED_CLASSES = ["blur", "noise", "jpeg", "lowlight", "haze", "rain", "sr", "none"]
LABEL_MAP = {
    "denoise": "noise",
    "sensor_noise": "noise",
    "poisson_noise": "noise",
    "motion_blur": "blur",
    "jpeg_artifacts": "jpeg",
}


def load_dataset(datasets_root="datasets/academic_subsets", n_per_class=20, datasets_map=None):
    images = []
    mapping = datasets_map or DATASETS
    for subset, true_label in mapping.items():
        deg_dir = os.path.join(datasets_root, subset, "degraded")
        gt_dir = os.path.join(datasets_root, subset, "ground_truth")
        if not os.path.exists(deg_dir):
            continue
        found = sorted(glob.glob(os.path.join(deg_dir, "*.png")))[:n_per_class]
        for f in found:
            gt_path = os.path.join(gt_dir, os.path.basename(f))
            if os.path.exists(gt_path):
                images.append({
                    "subset": subset,
                    "deg_path": f,
                    "gt_path": gt_path,
                    "true_label": true_label,
                })
    return images


def run_detector_eval(
    datasets_root="datasets/academic_subsets",
    results_dir="results",
    n_per_class=100,
):
    print("--- Evaluating Detector Accuracy ---")
    os.makedirs(results_dir, exist_ok=True)
    images = load_dataset(datasets_root=datasets_root, n_per_class=n_per_class)
    true_classes = list(DATASETS.values())
    conf_matrix = {t: {p: 0 for p in ALL_PRED_CLASSES} for t in true_classes}
    per_image = []

    for img_info in images:
        deg_path = img_info["deg_path"]
        true_label = img_info["true_label"]
        t0 = time.time()
        res = detect_degradation(deg_path, verbose=False)
        dt_ms = (time.time() - t0) * 1000.0
        raw_pred = res["primary"]
        pred_label = LABEL_MAP.get(raw_pred, raw_pred)
        if pred_label not in ALL_PRED_CLASSES:
            pred_label = "none"

        conf_matrix[true_label][pred_label] += 1
        per_image.append({
            "subset": img_info["subset"],
            "file": os.path.basename(deg_path),
            "true_label": true_label,
            "raw_pred": raw_pred,
            "pred_label": pred_label,
            "confidence": res.get("confidence", 0.0),
            "detect_ms": round(dt_ms, 3),
            **{f"score_{k}": v for k, v in res.get("scores", {}).items()},
        })

    df_counts = pd.DataFrame(conf_matrix).T
    df_counts.fillna(0, inplace=True)
    df_pct = df_counts.div(df_counts.sum(axis=1).replace(0, 1), axis=0) * 100.0

    df_counts.to_csv(os.path.join(results_dir, "detector_confusion_matrix_counts.csv"))
    df_pct.to_csv(os.path.join(results_dir, "detector_confusion_matrix_pct.csv"))
    pd.DataFrame(per_image).to_csv(
        os.path.join(results_dir, "detector_per_image.csv"), index=False
    )

    print("\nDetector Confusion Matrix (Counts)")
    print(df_counts)
    print("\nDetector Confusion Matrix (%)")
    print(df_pct.round(2))
    return df_counts, df_pct


def eval_image(deg_path, gt_path, **scheduler_kwargs):
    gt_img = cv2.imread(gt_path)
    deg_img = cv2.imread(deg_path)
    if gt_img is None or deg_img is None:
        return None
    if deg_img.shape != gt_img.shape:
        deg_img = cv2.resize(deg_img, (gt_img.shape[1], gt_img.shape[0]))
    base_ssim, base_psnr = compute_ssim_psnr(gt_img, deg_img)

    t0 = time.time()
    result = {}
    rest_ssim, rest_psnr = base_ssim, base_psnr
    try:
        result = run_three_stage_scheduler(deg_path, verbose=False, **scheduler_kwargs)
        rest_path = result.get("output_path")
        if rest_path and os.path.exists(rest_path):
            rest_img = cv2.imread(rest_path)
            if rest_img is not None:
                if rest_img.shape != gt_img.shape:
                    rest_img = cv2.resize(rest_img, (gt_img.shape[1], gt_img.shape[0]))
                rest_ssim, rest_psnr = compute_ssim_psnr(gt_img, rest_img)
    except Exception as e:
        print(f"Error evaluating {deg_path}: {e}")
    dt = time.time() - t0

    return {
        "file": os.path.basename(deg_path),
        "base_psnr": float(base_psnr),
        "rest_psnr": float(rest_psnr),
        "psnr_gain": float(rest_psnr - base_psnr),
        "base_ssim": float(base_ssim),
        "rest_ssim": float(rest_ssim),
        "ssim_gain": float(rest_ssim - base_ssim),
        "runtime_s": float(dt),
        "primary_detected": result.get("initial_detection", {}).get("primary", ""),
        "experts_used": "|".join(result.get("experts_used", [])),
        "rollback_count": int(result.get("rollback_count", 0)),
        "invocations": int(result.get("invocation_count", 0)),
    }


def _paired_stats(full_vals, other_vals):
    if len(full_vals) < 2 or len(full_vals) != len(other_vals):
        return {"p_wilcoxon": None, "p_ttest": None}
    diffs = np.asarray(full_vals) - np.asarray(other_vals)
    if np.allclose(diffs, 0.0):
        return {"p_wilcoxon": 1.0, "p_ttest": 1.0}
    try:
        _, pw = stats.wilcoxon(diffs)
        pw = float(pw)
    except Exception:
        pw = None
    try:
        _, pt = stats.ttest_rel(full_vals, other_vals)
        pt = float(pt)
    except Exception:
        pt = None
    return {"p_wilcoxon": pw, "p_ttest": pt}


def run_ablation_eval(
    datasets_root="datasets/academic_subsets",
    results_dir="results",
    n_per_class=20,
):
    print("\n--- Evaluating Ablation Study ---")
    os.makedirs(results_dir, exist_ok=True)
    images = load_dataset(datasets_root=datasets_root, n_per_class=n_per_class)
    print(f"Loaded {len(images)} images for Ablation Study.")

    configs = [
        ("Full MAIR++",        dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  disabled_experts=None)),
        ("- Quality Gate",     dict(use_memory=True,  use_quality_gate=False, use_redetection=True,  disabled_experts=None)),
        ("- Re-detection",     dict(use_memory=True,  use_quality_gate=True,  use_redetection=False, disabled_experts=None)),
        ("- CaseStore Memory", dict(use_memory=False, use_quality_gate=True,  use_redetection=True,  disabled_experts=None)),
        ("- FastJPEG Expert",  dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  disabled_experts={"swinir_jpeg", "opencv_fast_jpeg"})),
        ("- NAFNet Expert",    dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  disabled_experts={"nafnet_lite_denoise"})),
        ("- DCP Expert",       dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  disabled_experts={"dcp_dehaze"})),
        ("- Wiener Expert",    dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  disabled_experts={"wiener_deblur"})),
    ]

    summary = {}
    all_rows = []
    full_psnr_vec = None
    full_ssim_vec = None

    for name, kwargs in configs:
        t0 = time.time()
        rows = []
        for img_info in images:
            r = eval_image(img_info["deg_path"], img_info["gt_path"], **kwargs)
            if r is None:
                continue
            r["config"] = name
            r["subset"] = img_info["subset"]
            r["true_label"] = img_info["true_label"]
            rows.append(r)
            all_rows.append(r)

        psnr_gains = [r["psnr_gain"] for r in rows]
        ssim_gains = [r["ssim_gain"] for r in rows]
        rollbacks = sum(r["rollback_count"] for r in rows)

        if name == "Full MAIR++":
            full_psnr_vec = psnr_gains
            full_ssim_vec = ssim_gains
            p_stats = {"p_wilcoxon": None, "p_ttest": None}
            s_stats = {"p_wilcoxon": None, "p_ttest": None}
        else:
            p_stats = _paired_stats(full_psnr_vec, psnr_gains)
            s_stats = _paired_stats(full_ssim_vec, ssim_gains)

        summary[name] = {
            "n": len(rows),
            "base_psnr": float(np.mean([r["base_psnr"] for r in rows])) if rows else 0.0,
            "rest_psnr": float(np.mean([r["rest_psnr"] for r in rows])) if rows else 0.0,
            "psnr_gain_mean": float(np.mean(psnr_gains)) if psnr_gains else 0.0,
            "psnr_gain_std": float(np.std(psnr_gains, ddof=1)) if len(psnr_gains) > 1 else 0.0,
            "base_ssim": float(np.mean([r["base_ssim"] for r in rows])) if rows else 0.0,
            "rest_ssim": float(np.mean([r["rest_ssim"] for r in rows])) if rows else 0.0,
            "ssim_gain_mean": float(np.mean(ssim_gains)) if ssim_gains else 0.0,
            "ssim_gain_std": float(np.std(ssim_gains, ddof=1)) if len(ssim_gains) > 1 else 0.0,
            "rollbacks": int(rollbacks),
            "time_s": round(time.time() - t0, 2),
            "psnr_p_wilcoxon": p_stats["p_wilcoxon"],
            "psnr_p_ttest": p_stats["p_ttest"],
            "ssim_p_wilcoxon": s_stats["p_wilcoxon"],
            "ssim_p_ttest": s_stats["p_ttest"],
        }

    df_sum = pd.DataFrame.from_dict(summary, orient="index")
    df_sum.to_csv(os.path.join(results_dir, "ablation_summary.csv"))
    pd.DataFrame(all_rows).to_csv(os.path.join(results_dir, "ablation_per_image.csv"), index=False)
    with open(os.path.join(results_dir, "ablation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n" + str(df_sum))
    return df_sum


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-root", default="datasets/academic_subsets")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--det-per-class", type=int, default=100)
    parser.add_argument("--ablation-per-class", type=int, default=20)
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    run_detector_eval(
        datasets_root=args.datasets_root,
        results_dir=args.results_dir,
        n_per_class=args.det_per_class,
    )
    if not args.skip_ablation:
        run_ablation_eval(
            datasets_root=args.datasets_root,
            results_dir=args.results_dir,
            n_per_class=args.ablation_per_class,
        )
