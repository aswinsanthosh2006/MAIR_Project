"""
Isolated Tier 1 Gating & Threshold Ablation (Zero-Risk — Leaves Router v2 Untouched!)
=====================================================================================
Tests whether non-LLM quality-gating upgrades improve MiO100 PSNR/SSIM/LPIPS over
Router v2 (`8b84af8`) WITHOUT modifying `scheduler.py` or `core/learned_router.py`.

Variants compared against saved Router v2 (`mio100_phase3_router_v2_per_image.csv`):
  1. T1_ens   : Multi-metric NR-IQA consensus (MANIQA+MUSIQ+CLIP-IQA+NIQE, >=2/4 agree)
                + low-freq luminance drift guard (|dY|<=10 on non-scene-illum stages)
                + tightened safety floor (0.97 imaging/comp, 0.94 haze/lowlight)
  2. T1_alpha : T1_ens + test-time adaptive residual blending alpha in {0.0, 0.5, 0.75, 1.0}
  3. T1_cal   : T1_alpha + calibrated per-class thresholds (meanY<62 lowlight,
                haze>=0.38, denoise>=0.30, motion_blur>=0.40, rain>=0.55)

All outputs & caches stay strictly inside F:\\Mair.
"""

import argparse
import json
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

from core.learned_router import predict_degradations
from core.tool_registry import PROFILE_PREFERRED_EXPERTS, REGISTRY
from evaluation.no_ref_metrics import get_metric_suite
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr

DEFAULT_TARGET_COMBOS = [
    ("A", "defocus blur+jpeg compression artifact"),
    ("A", "motion blur+low resolution"),
    ("A", "rain+haze"),
    ("B", "motion blur+jpeg compression artifact"),
    ("B", "haze+noise"),
]


def _consensus_scores(suite, img_bgr: np.ndarray) -> dict:
    """Return individual NR-IQA metrics + normalized consensus scalar in [0, 1]."""
    maniqa = suite.score_one("maniqa", img_bgr) or 0.0
    musiq = (suite.score_one("musiq", img_bgr) or 0.0) / 100.0
    clipiqa = suite.score_one("clipiqa", img_bgr) or 0.0
    niqe_raw = suite.score_one("niqe", img_bgr)
    niqe_n = float(np.clip(1.0 - (niqe_raw / 15.0), 0.0, 1.0)) if niqe_raw is not None else 0.0
    comp = 0.35 * maniqa + 0.35 * musiq + 0.15 * clipiqa + 0.15 * niqe_n
    return {
        "maniqa": maniqa,
        "musiq_n": musiq,
        "clipiqa": clipiqa,
        "niqe_n": niqe_n,
        "comp": comp,
    }


def _agree_count(pre: dict, post: dict, eps: float = -0.005) -> int:
    return sum(
        1 for k in ("maniqa", "musiq_n", "clipiqa", "niqe_n")
        if post[k] >= pre[k] + eps
    )


def _mean_luma(img_bgr: np.ndarray) -> float:
    return float(np.mean(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)))


def _task_to_expert(task: str) -> str | None:
    if task == "motion_blur":
        return "restormer_motion_deblur"
    if task == "defocus_blur":
        return "restormer_defocus_deblur"
    return PROFILE_PREFERRED_EXPERTS["full"].get(task)


def _plan_tasks(scores: dict, img_bgr: np.ndarray, calibrated: bool) -> list[str]:
    mean_y = _mean_luma(img_bgr)
    if not calibrated:
        thr = {
            "jpeg": 0.45, "denoise": 0.45, "sr": 0.45,
            "motion_blur": 0.45, "defocus_blur": 0.45,
            "rain": 0.45, "haze": 0.45, "lowlight": 0.72,
        }
        dark_ok = mean_y < 78.0
    else:
        thr = {
            "jpeg": 0.45, "denoise": 0.30, "sr": 0.45,
            "motion_blur": 0.40, "defocus_blur": 0.45,
            "rain": 0.55, "haze": 0.38, "lowlight": 0.65,
        }
        dark_ok = mean_y < 62.0

    ordered = ("jpeg", "denoise", "sr", "motion_blur", "defocus_blur", "rain", "haze", "lowlight")
    tasks = []
    for t in ordered:
        if t == "lowlight" and not dark_ok:
            continue
        if scores.get(t, 0.0) >= thr[t]:
            tasks.append(t)
    if "sr" in tasks and "defocus_blur" in tasks:
        tasks.remove("defocus_blur")
    return tasks


def _run_pipeline_variant(
    suite,
    img_path: str,
    scores: dict,
    tmp_dir: str,
    use_alpha: bool,
    calibrated: bool,
):
    cur_img = cv2.imread(img_path)
    cur_path = img_path
    tasks = _plan_tasks(scores, cur_img, calibrated=calibrated)
    experts_used = []
    rollbacks = 0
    alphas_used = []

    for idx, task in enumerate(tasks):
        ek = _task_to_expert(task)
        if not ek or ek not in REGISTRY:
            continue
        entry = REGISTRY[ek]
        out_p = entry["fn"](cur_path)
        if not out_p or not os.path.exists(out_p):
            continue
        cand_img = cv2.imread(out_p)
        if cand_img is None:
            continue
        try:
            if os.path.abspath(out_p) != os.path.abspath(img_path):
                os.remove(out_p)
        except OSError:
            pass

        # Compare at candidate scale (for SR, compare vs bicubic 4x of cur_img)
        if task == "sr":
            ref_img = cv2.resize(cur_img, (cand_img.shape[1], cand_img.shape[0]), interpolation=cv2.INTER_CUBIC)
        else:
            if cand_img.shape != cur_img.shape:
                cand_img = cv2.resize(cand_img, (cur_img.shape[1], cur_img.shape[0]), interpolation=cv2.INTER_CUBIC)
            ref_img = cur_img

        pre_s = _consensus_scores(suite, ref_img)
        pre_y = _mean_luma(ref_img)
        floor = 0.94 if task in ("haze", "lowlight") else 0.97
        drift_cap = None if task in ("haze", "lowlight") else 10.0

        # Evaluate alpha=1.0 (and 0.5, 0.75 if enabled and same-res or SR-vs-bicubic)
        alpha_grid = (0.5, 0.75, 1.0) if use_alpha else (1.0,)
        best_a, best_img, best_s = 0.0, ref_img, pre_s

        for a in alpha_grid:
            if a == 1.0:
                blend = cand_img
            else:
                blend = np.clip(a * cand_img.astype(np.float32) + (1.0 - a) * ref_img.astype(np.float32), 0, 255).astype(np.uint8)

            # Low-frequency luminance drift guard for non-scene-illumination stages
            if drift_cap is not None and abs(_mean_luma(blend) - pre_y) > drift_cap:
                continue

            post_s = _consensus_scores(suite, blend)
            ratio = post_s["comp"] / max(pre_s["comp"], 1e-4)
            n_ok = _agree_count(pre_s, post_s)

            # Reject severe regressions or reward-hacking (single metric jumps while >=3 drop)
            if ratio < floor or n_ok < 2:
                continue
            if post_s["comp"] > best_s["comp"]:
                best_a, best_img, best_s = a, blend, post_s

        if best_a == 0.0:
            # For SR, still keep bicubic only? No, keep original size unchanged unless SR accepted.
            rollbacks += 1
            continue

        tmp_p = os.path.join(tmp_dir, f"t1_step_{idx}.png")
        cv2.imwrite(tmp_p, best_img)
        cur_img = best_img
        cur_path = tmp_p
        experts_used.append(f"{ek}@{best_a:.2f}")
        alphas_used.append(best_a)

    return cur_img, experts_used, rollbacks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mio-dir", default=os.path.join(ROOT, "datasets", "MiO100"))
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    parser.add_argument("--max-per-combo", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    tmp_dir = os.path.join(ROOT, "outputs", "tier1_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    base_df = pd.read_csv(os.path.join(args.results_dir, "mio100_phase3_router_v2_per_image.csv"))
    suite = get_metric_suite()
    mio_dir = Path(args.mio_dir)

    variants = [
        ("T1_ens",   False, False),
        ("T1_alpha", True,  False),
        ("T1_cal",   True,  True),
    ]

    rows = []
    t_all = time.time()
    for g, combo in DEFAULT_TARGET_COMBOS:
        c_dir = mio_dir / f"Group {g}" / combo
        files = sorted(c_dir.glob("*.png"))[: args.max_per_combo]
        tc = time.time()
        for dp in files:
            gp = mio_dir / dp.name
            if not gp.exists():
                continue
            gt = cv2.imread(str(gp))
            deg = cv2.imread(str(dp))
            if gt is None or deg is None:
                continue
            deg_eval = deg if deg.shape == gt.shape else cv2.resize(deg, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
            base_ssim, base_psnr = compute_ssim_psnr(gt, deg_eval)

            # Reuse saved Router v2 baseline row
            mrow = base_df[(base_df["group"] == g) & (base_df["combo"] == combo) & (base_df["file"] == dp.name)]
            if len(mrow):
                mr = mrow.iloc[0]
                rows.append({
                    "variant": "Router_v2",
                    "group": g, "combo": combo, "file": dp.name,
                    "base_psnr": float(mr["base_psnr"]),
                    "rest_psnr": float(mr["rest_psnr"]),
                    "psnr_gain": float(mr["psnr_gain"]),
                    "rest_ssim": float(mr["rest_ssim"]),
                    "rest_lpips": float(mr["rest_lpips"]),
                    "rest_musiq": float(mr["rest_musiq"]),
                    "rollbacks": int(mr["rollback_count"]),
                    "experts": str(mr["experts_used"]),
                    "time_s": float(mr["runtime_s"]),
                })

            det = predict_degradations(str(dp))
            scores = det["scores"]

            for vname, use_alpha, calibrated in variants:
                t0 = time.time()
                out_img, exps, rbs = _run_pipeline_variant(
                    suite, str(dp), scores, tmp_dir, use_alpha=use_alpha, calibrated=calibrated
                )
                dt = time.time() - t0
                if out_img.shape != gt.shape:
                    out_img = cv2.resize(out_img, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
                r_ssim, r_psnr = compute_ssim_psnr(gt, out_img)
                r_lpips = suite.score_one("lpips", out_img, gt)
                r_musiq = suite.score_one("musiq", out_img)
                rows.append({
                    "variant": vname,
                    "group": g, "combo": combo, "file": dp.name,
                    "base_psnr": float(base_psnr),
                    "rest_psnr": float(r_psnr),
                    "psnr_gain": float(r_psnr - base_psnr),
                    "rest_ssim": float(r_ssim),
                    "rest_lpips": float(r_lpips) if r_lpips is not None else np.nan,
                    "rest_musiq": float(r_musiq) if r_musiq is not None else np.nan,
                    "rollbacks": int(rbs),
                    "experts": "|".join(exps),
                    "time_s": float(dt),
                })

        df_c = pd.DataFrame([r for r in rows if r["group"] == g and r["combo"] == combo])
        print(f"\n[G{g}] {combo} ({time.time()-tc:.1f}s)", flush=True)
        for v in ("Router_v2", "T1_ens", "T1_alpha", "T1_cal"):
            sub = df_c[df_c["variant"] == v]
            print(
                f"  {v:10s} | PSNR {sub.rest_psnr.mean():5.2f} ({sub.psnr_gain.mean():+.2f}) "
                f"| SSIM {sub.rest_ssim.mean():.4f} | LPIPS {sub.rest_lpips.mean():.3f} "
                f"| MUSIQ {sub.rest_musiq.mean():4.1f} | rb={int(sub.rollbacks.sum()):2d} | {sub.time_s.mean():.1f}s",
                flush=True,
            )

    df = pd.DataFrame(rows)
    per_csv = os.path.join(args.results_dir, "tier1_gating_ablation_per_image.csv")
    df.to_csv(per_csv, index=False)

    summary = df.groupby("variant").agg(
        n=("file", "count"),
        base_psnr=("base_psnr", "mean"),
        rest_psnr=("rest_psnr", "mean"),
        psnr_gain=("psnr_gain", "mean"),
        rest_ssim=("rest_ssim", "mean"),
        rest_lpips=("rest_lpips", "mean"),
        rest_musiq=("rest_musiq", "mean"),
        rollbacks=("rollbacks", "sum"),
        avg_time_s=("time_s", "mean"),
    ).reset_index()
    summary.to_csv(os.path.join(args.results_dir, "tier1_gating_ablation_summary.csv"), index=False)

    lines = [
        "# Tier 1 Isolated Gating & Threshold Ablation (vs Saved Router v2)",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Combos: {len(DEFAULT_TARGET_COMBOS)} × {args.max_per_combo} = {len(DEFAULT_TARGET_COMBOS)*args.max_per_combo} images | Total time: {time.time()-t_all:.1f}s",
        "",
        "## Overall Summary (5 Target Combos)",
        "",
        "| Variant | n | PSNR (D→R) | Gain | SSIM | LPIPS ↓ | MUSIQ ↑ | Rollbacks | Time (s/img) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| `{r['variant']}` | {int(r['n'])} | {r['base_psnr']:.2f}→{r['rest_psnr']:.2f} | {r['psnr_gain']:+.2f} "
            f"| {r['rest_ssim']:.4f} | {r['rest_lpips']:.3f} | {r['rest_musiq']:.1f} | {int(r['rollbacks'])} | {r['avg_time_s']:.2f} |"
        )
    lines += ["", "## Per-Combo Breakdown", "", "| G | Combo | Variant | PSNR | Gain | SSIM | LPIPS ↓ | MUSIQ ↑ | Rollbacks |", "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for (g, c, v), sub in df.groupby(["group", "combo", "variant"]):
        lines.append(
            f"| {g} | `{c}` | `{v}` | {sub.rest_psnr.mean():.2f} | {sub.psnr_gain.mean():+.2f} "
            f"| {sub.rest_ssim.mean():.4f} | {sub.rest_lpips.mean():.3f} | {sub.rest_musiq.mean():.1f} | {int(sub.rollbacks.sum())} |"
        )
    out_md = os.path.join(args.results_dir, "TIER1_GATING_ABLATION_REPORT.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[REPORT] Saved {out_md}", flush=True)


if __name__ == "__main__":
    main()
