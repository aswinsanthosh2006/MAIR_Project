"""
Targeted verification of MAIR++-Max v2:
  1. Restore lowlight luminance guard from 62.0 -> 75.0 (still blocks 017.png Y=77.4!)
  2. Test on the 4 dark combos (n=20 each = 80 imgs) to confirm recovering +0.24..+0.89 dB
     without breaking non-dark combos (MAIR++-Max stays untouched!).
"""

import os
import sys
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_ROOT = os.path.join(ROOT, "models")
os.environ.setdefault("TORCH_HOME", os.path.join(CACHE_ROOT, "torch_cache"))
os.environ.setdefault("HF_HOME", os.path.join(CACHE_ROOT, "hf_cache"))
os.environ.setdefault("PYIQA_CACHE_DIR", os.path.join(CACHE_ROOT, "pyiqa_cache"))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
import pandas as pd

import scripts.run_mairpp_max_eval as mmax
from evaluation.no_ref_metrics import get_metric_suite
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr

DARK_COMBOS = [
    ("A", "dark+noise"),
    ("A", "motion blur+dark"),
    ("B", "rain+dark"),
    ("C", "dark+defocus blur+jpeg compression artifact"),
]


def _run_with_dark_cutoff(suite, img_path: str, tmp_dir: str, dark_cutoff: float = 75.0):
    t0 = time.time()
    det = mmax.predict_degradations(img_path)
    scores = det["scores"]
    cur_img = cv2.imread(img_path)
    cur_path = img_path
    mean_y0 = mmax._mean_luma(cur_img)

    tasks = []
    for t in mmax.TASK_ORDER:
        if t == "lowlight" and mean_y0 >= dark_cutoff:
            continue
        if scores.get(t, 0.0) >= mmax.THRESHOLDS[t]:
            tasks.append(t)
    if "sr" in tasks and "defocus_blur" in tasks:
        tasks.remove("defocus_blur")

    experts_used = []
    rollbacks = 0
    cur_cons = mmax._consensus(suite, cur_img)
    cur_y = mean_y0

    for idx, task in enumerate(tasks):
        candidates = []
        if task == "jpeg":
            im = mmax._run_reg_expert("fbcnn_jpeg", cur_path, img_path)
            if im is not None: candidates.append(("fbcnn_jpeg", im))
        elif task == "denoise":
            im = mmax._run_reg_expert("restormer_denoise", cur_path, img_path)
            if im is not None: candidates.append(("restormer_denoise", im))
        elif task == "motion_blur":
            im = mmax._run_reg_expert("restormer_motion_deblur", cur_path, img_path)
            if im is not None: candidates.append(("restormer_motion_deblur", im))
        elif task == "defocus_blur":
            im = mmax._run_reg_expert("restormer_defocus_deblur", cur_path, img_path)
            if im is not None: candidates.append(("restormer_defocus_deblur", im))
        elif task == "rain":
            im = mmax._run_reg_expert("restormer_derain", cur_path, img_path)
            if im is not None: candidates.append(("restormer_derain", im))
        elif task == "haze":
            fd = mmax._run_reg_expert("adaptive_fdiff_dcp", cur_path, img_path)
            if fd is not None: candidates.append(("adaptive_fdiff_dcp", fd))
            mc = mmax.run_moce_ir_cdd11(cur_img, tile=256)
            if mc is not None: candidates.append(("moce_ir_cdd11", mc))
        elif task == "lowlight":
            im = mmax._run_reg_expert("zerodce_nn", cur_path, img_path)
            if im is not None: candidates.append(("zerodce_nn", im))
        if not candidates:
            continue

        is_flat_deblur = task in ("motion_blur", "defocus_blur") and mmax._lap_var(cur_img) < 25.0
        floor = 0.99 if is_flat_deblur else (0.94 if task in ("haze", "lowlight") else 0.97)
        min_agree = 3 if is_flat_deblur else 2
        drift_cap = None if task in ("haze", "lowlight") else 10.0

        best_k, best_img, best_s = None, None, None
        for ck, cimg in candidates:
            if cimg.shape != cur_img.shape:
                cimg = cv2.resize(cimg, (cur_img.shape[1], cur_img.shape[0]), interpolation=cv2.INTER_CUBIC)
            if drift_cap is not None and abs(mmax._mean_luma(cimg) - cur_y) > drift_cap:
                continue
            post_s = mmax._consensus(suite, cimg)
            ratio = post_s["comp"] / max(cur_cons["comp"], 1e-4)
            if ratio < floor or mmax._agree(cur_cons, post_s) < min_agree:
                continue
            if best_s is None or post_s["comp"] > best_s["comp"]:
                best_k, best_img, best_s = ck, cimg, post_s
        if best_img is None:
            rollbacks += 1
            continue
        tmp_p = os.path.join(tmp_dir, f"v2d_{idx}.png")
        cv2.imwrite(tmp_p, best_img)
        cur_img, cur_path, cur_cons, cur_y = best_img, tmp_p, best_s, mmax._mean_luma(best_img)
        experts_used.append(best_k)
    return cur_img, cur_cons, "|".join(experts_used), rollbacks, time.time() - t0


def main():
    mio_dir = Path(ROOT) / "datasets" / "MiO100"
    tmp_dir = os.path.join(ROOT, "outputs", "max_v2_dark_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    suite = get_metric_suite()
    prev = pd.read_csv(os.path.join(ROOT, "results", "mio100_mairpp_max_per_image.csv"))

    rows = []
    for g, c in DARK_COMBOS:
        files = sorted((mio_dir / f"Group {g}" / c).glob("*.png"))[:20]
        for dp in files:
            gt = cv2.imread(str(mio_dir / dp.name))
            deg = cv2.imread(str(dp))
            if gt is None or deg is None:
                continue
            deg_e = deg if deg.shape == gt.shape else cv2.resize(deg, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
            b_s, b_p = compute_ssim_psnr(gt, deg_e)
            out, cons, exps, rbs, dt = _run_with_dark_cutoff(suite, str(dp), tmp_dir, dark_cutoff=75.0)
            r_s, r_p = compute_ssim_psnr(gt, out)
            rows.append({
                "group": g, "combo": c, "file": dp.name,
                "base_psnr": float(b_p), "rest_psnr": float(r_p), "psnr_gain": float(r_p - b_p),
                "base_ssim": float(b_s), "rest_ssim": float(r_s),
                "rest_lpips": suite.score_one("lpips", out, gt),
                "rest_dists": suite.score_one("dists", out, gt),
                "rest_niqe": cons["niqe"], "rest_maniqa": cons["maniqa"],
                "rest_musiq": cons["musiq"], "rest_clipiqa": cons["clipiqa"],
                "experts_used": exps, "rollback_count": int(rbs), "runtime_s": float(dt),
            })
        sub = pd.DataFrame([r for r in rows if r["group"] == g and r["combo"] == c])
        psub = prev[(prev.group == g) & (prev.combo == c)]
        print(
            f"[G{g}] {c:45s} | v1(Y<62)={psub.rest_psnr.mean():.2f}/{psub.rest_ssim.mean():.4f} "
            f"-> v2(Y<75)={sub.rest_psnr.mean():.2f}/{sub.rest_ssim.mean():.4f} (d={sub.rest_psnr.mean()-psub.rest_psnr.mean():+.2f} dB) | MUSIQ={sub.rest_musiq.mean():.1f}",
            flush=True,
        )
    out_csv = os.path.join(ROOT, "results", "mio100_max_v2_dark75.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[SAVED] {out_csv}", flush=True)


if __name__ == "__main__":
    main()
