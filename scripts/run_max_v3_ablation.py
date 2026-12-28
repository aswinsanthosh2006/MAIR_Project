"""
Statistical Component Ablation for MAIR++-Max v3 (Paired Wilcoxon + Cohen's d)
==============================================================================
Compares the full MAIR++-Max v3 stack against dropping each major contribution
on a balanced stratified MiO100 subset (default n=48: 3 images/combo x 16 combos).
Outputs: results/max_v3_ablation_summary.csv & results/MAX_V3_ABLATION_REPORT.md
"""

import argparse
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
from scipy import stats

import scripts.run_mairpp_max_eval as mmax
from experts._specialists_v3_runner import run_retinexformer
from evaluation.no_ref_metrics import get_metric_suite
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr


def _cohens_d(diff: np.ndarray) -> float:
    sd = np.std(diff, ddof=1)
    return float(np.mean(diff) / sd) if sd > 1e-8 else 0.0


def run_ablation_cfg(suite, img_path: str, tmp_dir: str, cfg: dict):
    t0 = time.time()
    det = mmax.predict_degradations(img_path)
    scores = det["scores"]
    cur_img = cv2.imread(img_path)
    cur_path = img_path
    mean_y0 = mmax._mean_luma(cur_img)

    thr = {
        "jpeg": 0.45, "denoise": 0.30, "sr": 0.45,
        "motion_blur": 0.40, "defocus_blur": 0.45,
        "rain": 0.55, "haze": 0.38, "lowlight": 0.45,
    }
    dark_cut = 75.0 if cfg.get("use_dark_guard", True) else 255.0

    tasks = []
    for t in mmax.TASK_ORDER:
        if t == "lowlight" and mean_y0 >= dark_cut:
            continue
        if scores.get(t, 0.0) >= thr[t]:
            tasks.append(t)
    if "sr" in tasks and "defocus_blur" in tasks:
        tasks.remove("defocus_blur")

    cur_cons = mmax._consensus(suite, cur_img)
    cur_y = mean_y0
    rbs = 0

    for idx, task in enumerate(tasks):
        candidates = []
        if task == "sr":
            use_c = cfg.get("use_classical_sr", True) and scores.get("motion_blur", 0.0) >= scores.get("defocus_blur", 0.0) and scores.get("motion_blur", 0.0) >= 0.25
            if use_c and os.path.exists(mmax.CLASSICAL_SR_PATH):
                candidates.append(("swinir_classical_sr", mmax.run_swinir_classical_sr_x4(cur_img, mmax.CLASSICAL_SR_PATH)))
            else:
                candidates.append(("swinir_real_sr_psnr", mmax.run_swinir_real_sr_x4(cur_img, mmax.REAL_SR_PATH)))
        elif task == "haze":
            if cfg.get("use_fdiff", True):
                fd = mmax._run_reg_expert("adaptive_fdiff_dcp", cur_path, img_path)
                if fd is not None: candidates.append(("adaptive_fdiff_dcp", fd))
            if cfg.get("use_moce", True):
                mc = mmax.run_moce_ir_cdd11(cur_img, tile=256)
                if mc is not None: candidates.append(("moce_ir_cdd11", mc))
        elif task == "lowlight":
            zd = mmax._run_reg_expert("zerodce_nn", cur_path, img_path)
            if zd is not None: candidates.append(("zerodce_nn", zd))
            if cfg.get("use_rf", True):
                rf = run_retinexformer(cur_img, variant="fivek", flip_tta=False)
                if rf is not None: candidates.append(("retinexformer_fivek", rf))
        else:
            kmap = {
                "jpeg": "fbcnn_jpeg", "denoise": "restormer_denoise",
                "motion_blur": "restormer_motion_deblur", "defocus_blur": "restormer_defocus_deblur",
                "rain": "restormer_derain",
            }
            im = mmax._run_reg_expert(kmap[task], cur_path, img_path)
            if im is not None: candidates.append((kmap[task], im))

        if not candidates:
            continue

        if not cfg.get("use_gate", True):
            best_img = candidates[0][1]
            if task != "sr" and best_img.shape != cur_img.shape:
                best_img = cv2.resize(best_img, (cur_img.shape[1], cur_img.shape[0]), interpolation=cv2.INTER_CUBIC)
            tmp_p = os.path.join(tmp_dir, f"ab_{idx}.png")
            cv2.imwrite(tmp_p, best_img)
            cur_img, cur_path = best_img, tmp_p
            cur_cons = mmax._consensus(suite, cur_img)
            cur_y = mmax._mean_luma(cur_img)
            continue

        if task == "sr":
            c_h, c_w = candidates[0][1].shape[:2]
            ref_img = cv2.resize(cur_img, (c_w, c_h), interpolation=cv2.INTER_CUBIC)
            pre_s = mmax._consensus(suite, ref_img)
            pre_y = mmax._mean_luma(ref_img)
        else:
            pre_s, pre_y = cur_cons, cur_y

        is_flat = task in ("motion_blur", "defocus_blur") and mmax._lap_var(cur_img) < 25.0
        floor = 0.99 if is_flat else (0.94 if task in ("haze", "lowlight") else 0.97)
        min_ag = 3 if is_flat else 2
        dcap = None if task in ("haze", "lowlight") else 10.0

        best_img, best_s = None, None
        for _, cimg in candidates:
            if task != "sr" and cimg.shape != cur_img.shape:
                cimg = cv2.resize(cimg, (cur_img.shape[1], cur_img.shape[0]), interpolation=cv2.INTER_CUBIC)
            if dcap is not None and abs(mmax._mean_luma(cimg) - pre_y) > dcap:
                continue
            ps = mmax._consensus(suite, cimg)
            if (ps["comp"] / max(pre_s["comp"], 1e-4)) < floor or mmax._agree(pre_s, ps) < min_ag:
                continue
            if best_s is None or ps["comp"] > best_s["comp"]:
                best_img, best_s = cimg, ps
        if best_img is None:
            rbs += 1
            continue
        tmp_p = os.path.join(tmp_dir, f"ab_{idx}.png")
        cv2.imwrite(tmp_p, best_img)
        cur_img, cur_path, cur_cons, cur_y = best_img, tmp_p, best_s, mmax._mean_luma(best_img)

    return cur_img, rbs, time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-combo", type=int, default=3)
    args = parser.parse_args()
    mio = Path(ROOT) / "datasets" / "MiO100"
    tmp_dir = os.path.join(ROOT, "outputs", "max_v3_ab_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    suite = get_metric_suite()

    configs = [
        ("Full MAIR++-Max v3", dict()),
        ("- Retinexformer-FiveK", dict(use_rf=False)),
        ("- MoCE-IR CDD11", dict(use_moce=False)),
        ("- Adaptive FDiff+DCP", dict(use_fdiff=False)),
        ("- Blur-Aware Classical SR", dict(use_classical_sr=False)),
        ("- Consensus NR-IQA Gate", dict(use_gate=False)),
        ("- Luminance Guard", dict(use_dark_guard=False)),
    ]

    samples = []
    for g in ("A", "B", "C"):
        for c_dir in sorted(p for p in (mio / f"Group {g}").iterdir() if p.is_dir()):
            for dp in sorted(c_dir.glob("*.png"))[: args.per_combo]:
                gp = mio / dp.name
                if gp.exists():
                    samples.append((g, c_dir.name, dp, gp))

    rows = []
    for name, cfg in configs:
        t0 = time.time()
        for g, c, dp, gp in samples:
            gt = cv2.imread(str(gp))
            deg = cv2.imread(str(dp))
            deg_e = deg if deg.shape == gt.shape else cv2.resize(deg, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
            b_s, b_p = compute_ssim_psnr(gt, deg_e)
            out, rbs, dt = run_ablation_cfg(suite, str(dp), tmp_dir, cfg)
            out_e = out if out.shape == gt.shape else cv2.resize(out, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
            r_s, r_p = compute_ssim_psnr(gt, out_e)
            rows.append({
                "config": name, "group": g, "combo": c, "file": dp.name,
                "psnr": float(r_p), "psnr_gain": float(r_p - b_p),
                "ssim": float(r_s), "ssim_gain": float(r_s - b_s),
                "rollbacks": int(rbs), "time_s": float(dt),
            })
        sub = pd.DataFrame([r for r in rows if r["config"] == name])
        print(f"{name:26s} | n={len(sub)} | PSNR {sub.psnr.mean():.2f} ({sub.psnr_gain.mean():+.2f}) | SSIM {sub.ssim.mean():.4f} | rb={int(sub.rollbacks.sum()):2d} | {time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "max_v3_ablation_per_image.csv"), index=False)
    full = df[df.config == "Full MAIR++-Max v3"].sort_values(["group", "combo", "file"])
    summary = []
    for name, _ in configs:
        sub = df[df.config == name].sort_values(["group", "combo", "file"])
        diff = sub["psnr"].to_numpy() - full["psnr"].to_numpy()
        p_w = np.nan if name == "Full MAIR++-Max v3" else (1.0 if np.allclose(diff, 0) else float(stats.wilcoxon(diff).pvalue))
        d_val = 0.0 if name == "Full MAIR++-Max v3" else _cohens_d(diff)
        summary.append({
            "config": name, "n": int(len(sub)),
            "psnr": float(sub.psnr.mean()), "psnr_gain": float(sub.psnr_gain.mean()),
            "delta_vs_full": float(np.mean(diff)),
            "ssim": float(sub.ssim.mean()), "rollbacks": int(sub.rollbacks.sum()),
            "wilcoxon_p": p_w, "cohens_d": d_val, "time_s": float(sub.time_s.mean()),
        })
    sdf = pd.DataFrame(summary)
    sdf.to_csv(os.path.join(ROOT, "results", "max_v3_ablation_summary.csv"), index=False)
    print("\n=== SUMMARY ===")
    print(sdf.round(4).to_string())


if __name__ == "__main__":
    main()
