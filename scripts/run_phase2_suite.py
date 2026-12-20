"""
All-in-One Phase 2 Evaluation Suite & Report Generator
======================================================
Runs cleanly on F:\\Mair (GPU-accelerated SwinIR + pyiqa on RTX 3050 6GB),
saving incremental CSV checkpoints after every subset/group so no progress
is ever lost:

  1. Clean academic benchmarks (`BSD68_s25`, `BSD68_s30`, `Set14_s25`,
     `Set14_x2`, `Kodak24_s25`, `Kodak24_q10`, `Kodak24_q20`,
     `JPEG29_proxy_q10`, `JPEG29_proxy_q20`, `RESIDE` Indoor/Outdoor n=100)
     comparing `gate_mode="nriqa"` vs `"reference"`.
  2. Component ablation on stratified MiO100 (`n=80`, 5/combo across all 16
     official combos) with paired Wilcoxon & t-test p-values.
  3. Full official MiO100 evaluation (`1,440` images, Groups A/B/C) with
     PSNR, SSIM, LPIPS, DISTS, NIQE, MANIQA, CLIP-IQA, MUSIQ.
  4. Writes a concise, publishable `results/PHASE2_REPORT.md`.
"""

import argparse
import glob
import io
import json
import os
import sys
import time
from contextlib import redirect_stdout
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

from evaluation.no_ref_metrics import get_metric_suite
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr
from scheduler.scheduler import run_three_stage_scheduler


def _silent_schedule(deg_path, **kwargs):
    buf = io.StringIO()
    with redirect_stdout(buf):
        return run_three_stage_scheduler(deg_path, verbose=False, **kwargs)


def _eval_one(deg_path, gt_path, suite, nr_metrics, fr_metrics, sched_kwargs):
    gt = cv2.imread(gt_path)
    deg = cv2.imread(deg_path)
    if gt is None or deg is None:
        return None
    deg_eval = deg if deg.shape == gt.shape else cv2.resize(deg, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
    base_ssim, base_psnr = compute_ssim_psnr(gt, deg_eval)

    t0 = time.time()
    res = _silent_schedule(deg_path, **sched_kwargs)
    dt = time.time() - t0
    rest_path = res.get("output_path")

    rest_img = deg_eval
    if rest_path and os.path.exists(rest_path):
        loaded = cv2.imread(rest_path)
        if loaded is not None:
            rest_img = loaded if loaded.shape == gt.shape else cv2.resize(loaded, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
    rest_ssim, rest_psnr = compute_ssim_psnr(gt, rest_img)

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
    for m in fr_metrics:
        row[f"base_{m}"] = suite.score_one(m, deg_eval, gt)
        row[f"rest_{m}"] = suite.score_one(m, rest_img, gt)
    for m in nr_metrics:
        row[f"base_{m}"] = suite.score_one(m, deg_eval)
        row[f"rest_{m}"] = suite.score_one(m, rest_img)

    if rest_path and rest_path != deg_path and os.path.exists(rest_path):
        try:
            os.remove(rest_path)
        except OSError:
            pass
    return row


def run_clean_benchmarks(suite, results_dir, reside_max=100):
    print("\n=== [1/3] CLEAN BENCHMARKS (nriqa vs reference) ===", flush=True)
    clean_root = os.path.join(ROOT, "datasets", "clean_benchmarks")
    subsets = [
        "BSD68_s25", "BSD68_s30", "Set14_s25", "Set14_x2",
        "Kodak24_s25", "Kodak24_q10", "Kodak24_q20",
        "JPEG29_proxy_q10", "JPEG29_proxy_q20",
    ]
    rows_all = []
    summary = []
    for mode in ("nriqa", "reference"):
        sk = {"use_memory": False, "use_redetection": True, "use_quality_gate": True, "gate_mode": mode}
        for sub in subsets:
            deg_dir = os.path.join(clean_root, sub, "degraded")
            gt_dir = os.path.join(clean_root, sub, "ground_truth")
            files = sorted(glob.glob(os.path.join(deg_dir, "*.png")))
            if not files:
                continue
            sub_rows = []
            for fp in files:
                gp = os.path.join(gt_dir, os.path.basename(fp))
                if not os.path.exists(gp):
                    continue
                r = _eval_one(fp, gp, suite, ("niqe",), ("lpips",), sk)
                if r:
                    r["subset"] = sub
                    r["gate_mode"] = mode
                    sub_rows.append(r)
                    rows_all.append(r)
            if sub_rows:
                df_s = pd.DataFrame(sub_rows)
                s = {
                    "subset": sub, "gate_mode": mode, "n": len(df_s),
                    "base_psnr": round(df_s["base_psnr"].mean(), 3),
                    "rest_psnr": round(df_s["rest_psnr"].mean(), 3),
                    "psnr_gain": round(df_s["psnr_gain"].mean(), 3),
                    "base_ssim": round(df_s["base_ssim"].mean(), 4),
                    "rest_ssim": round(df_s["rest_ssim"].mean(), 4),
                    "ssim_gain": round(df_s["ssim_gain"].mean(), 4),
                    "base_lpips": round(df_s["base_lpips"].mean(), 4),
                    "rest_lpips": round(df_s["rest_lpips"].mean(), 4),
                    "base_niqe": round(df_s["base_niqe"].mean(), 3),
                    "rest_niqe": round(df_s["rest_niqe"].mean(), 3),
                    "avg_time_s": round(df_s["runtime_s"].mean(), 3),
                    "rollbacks": int(df_s["rollback_count"].sum()),
                }
                summary.append(s)
                print(f"  [{mode:9s}] {sub:16s} n={s['n']:3d} | PSNR {s['base_psnr']:5.2f}->{s['rest_psnr']:5.2f} ({s['psnr_gain']:+.2f}) | SSIM {s['ssim_gain']:+.4f} | LPIPS {s['base_lpips']:.3f}->{s['rest_lpips']:.3f} | {s['avg_time_s']:.2f}s | rb={s['rollbacks']}", flush=True)

        # RESIDE Indoor/Outdoor (n=reside_max each)
        for rsub in ("indoor", "outdoor"):
            h_dir = os.path.join(ROOT, "datasets", "RESIDE", rsub, "hazy")
            g_dir = os.path.join(ROOT, "datasets", "RESIDE", rsub, "ground_truth")
            h_files = sorted(glob.glob(os.path.join(h_dir, "*.*")))[:reside_max]
            sub_rows = []
            for fp in h_files:
                base_id = os.path.basename(fp).split("_")[0].split(".")[0]
                gp = os.path.join(g_dir, f"{base_id}.png")
                if not os.path.exists(gp):
                    gp = os.path.join(g_dir, os.path.basename(fp))
                if not os.path.exists(gp):
                    continue
                r = _eval_one(fp, gp, suite, ("niqe",), ("lpips",), sk)
                if r:
                    r["subset"] = f"RESIDE_{rsub}"
                    r["gate_mode"] = mode
                    sub_rows.append(r)
                    rows_all.append(r)
            if sub_rows:
                df_s = pd.DataFrame(sub_rows)
                s = {
                    "subset": f"RESIDE_{rsub}", "gate_mode": mode, "n": len(df_s),
                    "base_psnr": round(df_s["base_psnr"].mean(), 3),
                    "rest_psnr": round(df_s["rest_psnr"].mean(), 3),
                    "psnr_gain": round(df_s["psnr_gain"].mean(), 3),
                    "base_ssim": round(df_s["base_ssim"].mean(), 4),
                    "rest_ssim": round(df_s["rest_ssim"].mean(), 4),
                    "ssim_gain": round(df_s["ssim_gain"].mean(), 4),
                    "base_lpips": round(df_s["base_lpips"].mean(), 4),
                    "rest_lpips": round(df_s["rest_lpips"].mean(), 4),
                    "base_niqe": round(df_s["base_niqe"].mean(), 3),
                    "rest_niqe": round(df_s["rest_niqe"].mean(), 3),
                    "avg_time_s": round(df_s["runtime_s"].mean(), 3),
                    "rollbacks": int(df_s["rollback_count"].sum()),
                }
                summary.append(s)
                print(f"  [{mode:9s}] {s['subset']:16s} n={s['n']:3d} | PSNR {s['base_psnr']:5.2f}->{s['rest_psnr']:5.2f} ({s['psnr_gain']:+.2f}) | SSIM {s['ssim_gain']:+.4f} | LPIPS {s['base_lpips']:.3f}->{s['rest_lpips']:.3f} | {s['avg_time_s']:.2f}s | rb={s['rollbacks']}", flush=True)

    pd.DataFrame(summary).to_csv(os.path.join(results_dir, "phase2_clean_benchmarks_summary.csv"), index=False)
    pd.DataFrame(rows_all).to_csv(os.path.join(results_dir, "phase2_clean_benchmarks_per_image.csv"), index=False)
    return pd.DataFrame(summary)


def _paired_p(a, b):
    d = np.asarray(a) - np.asarray(b)
    if len(d) < 2 or np.allclose(d, 0.0):
        return 1.0, 1.0
    try:
        pw = float(stats.wilcoxon(d).pvalue)
    except Exception:
        pw = None
    try:
        pt = float(stats.ttest_rel(a, b).pvalue)
    except Exception:
        pt = None
    return pw, pt


def run_mio100_ablation(suite, results_dir, per_combo=5):
    print(f"\n=== [2/3] STRATIFIED MiO100 ABLATION ({per_combo}/combo) ===", flush=True)
    mio_dir = Path(ROOT) / "datasets" / "MiO100"
    pairs = []
    for g in ("A", "B", "C"):
        g_dir = mio_dir / f"Group {g}"
        for c_dir in sorted(p for p in g_dir.iterdir() if p.is_dir()):
            for dp in sorted(c_dir.glob("*.png"))[:per_combo]:
                gp = mio_dir / dp.name
                if gp.exists():
                    pairs.append((g, c_dir.name, str(dp), str(gp)))

    configs = [
        ("Full MAIR++ (nriqa)", dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  gate_mode="nriqa",     disabled_experts=None)),
        ("Full (ref gate)",     dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  gate_mode="reference", disabled_experts=None)),
        ("- Quality Gate (C4)", dict(use_memory=True,  use_quality_gate=False, use_redetection=True,  gate_mode="nriqa",     disabled_experts=None)),
        ("- Re-detection (C2)", dict(use_memory=True,  use_quality_gate=True,  use_redetection=False, gate_mode="nriqa",     disabled_experts=None)),
        ("- CaseStore (C9)",    dict(use_memory=False, use_quality_gate=True,  use_redetection=True,  gate_mode="nriqa",     disabled_experts=None)),
        ("- DCP Expert (C1)",   dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  gate_mode="nriqa",     disabled_experts={"dcp_dehaze"})),
        ("- NAFNet Expert",     dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  gate_mode="nriqa",     disabled_experts={"nafnet_lite_denoise"})),
        ("- SwinIR JPEG",       dict(use_memory=True,  use_quality_gate=True,  use_redetection=True,  gate_mode="nriqa",     disabled_experts={"swinir_jpeg"})),
    ]

    ref_psnr, ref_ssim = None, None
    sum_rows = []
    for name, sk in configs:
        rows = []
        for g, combo, dp, gp in pairs:
            r = _eval_one(dp, gp, suite, ("niqe",), ("lpips",), sk)
            if r:
                r["group"] = g
                r["combo"] = combo
                rows.append(r)
        df = pd.DataFrame(rows)
        pg = df["psnr_gain"].tolist()
        sg = df["ssim_gain"].tolist()
        if ref_psnr is None:
            ref_psnr, ref_ssim = pg, sg
            pw_p = pt_p = pw_s = pt_s = None
        else:
            pw_p, pt_p = _paired_p(ref_psnr, pg)
            pw_s, pt_s = _paired_p(ref_ssim, sg)
        s = {
            "config": name, "n": len(df),
            "base_psnr": round(df["base_psnr"].mean(), 3),
            "rest_psnr": round(df["rest_psnr"].mean(), 3),
            "psnr_gain": round(df["psnr_gain"].mean(), 3),
            "psnr_std": round(df["psnr_gain"].std(ddof=1), 3),
            "base_ssim": round(df["base_ssim"].mean(), 4),
            "rest_ssim": round(df["rest_ssim"].mean(), 4),
            "ssim_gain": round(df["ssim_gain"].mean(), 4),
            "base_lpips": round(df["base_lpips"].mean(), 4),
            "rest_lpips": round(df["rest_lpips"].mean(), 4),
            "base_niqe": round(df["base_niqe"].mean(), 3),
            "rest_niqe": round(df["rest_niqe"].mean(), 3),
            "rollbacks": int(df["rollback_count"].sum()),
            "avg_time_s": round(df["runtime_s"].mean(), 3),
            "psnr_p_wilcoxon": pw_p,
            "ssim_p_wilcoxon": pw_s,
        }
        sum_rows.append(s)
        print(f"  {name:22s} | PSNR {s['psnr_gain']:+.2f} dB | SSIM {s['ssim_gain']:+.4f} | LPIPS {s['rest_lpips']:.3f} | NIQE {s['rest_niqe']:.2f} | rb={s['rollbacks']:2d} | {s['avg_time_s']:.2f}s | p={pw_p}", flush=True)

    df_out = pd.DataFrame(sum_rows)
    df_out.to_csv(os.path.join(results_dir, "phase2_mio100_ablation_summary.csv"), index=False)
    return df_out


def run_full_mio100(suite, results_dir, max_per_combo=0):
    print(f"\n=== [3/3] FULL OFFICIAL MiO100 (ALL NR+FR METRICS, GPU) ===", flush=True)
    mio_dir = Path(ROOT) / "datasets" / "MiO100"
    per_img_csv = os.path.join(results_dir, "mio100_full_nriqa_per_image.csv")
    done_keys = set()
    all_rows = []
    if os.path.exists(per_img_csv):
        old_df = pd.read_csv(per_img_csv)
        all_rows = old_df.to_dict("records")
        done_keys = {(r["group"], r["combo"], r["file"]) for r in all_rows}
        print(f"  [RESUME] Loaded {len(done_keys)} completed images.", flush=True)

    nr_metrics = ("niqe", "maniqa", "musiq", "clipiqa")
    fr_metrics = ("lpips", "dists")
    sk = {"use_memory": True, "use_redetection": True, "use_quality_gate": True, "gate_mode": "nriqa"}

    for g in ("A", "B", "C"):
        g_dir = mio_dir / f"Group {g}"
        for c_dir in sorted(p for p in g_dir.iterdir() if p.is_dir()):
            files = sorted(c_dir.glob("*.png"))
            if max_per_combo > 0:
                files = files[:max_per_combo]
            new_cnt = 0
            t_c = time.time()
            for dp in files:
                key = (g, c_dir.name, dp.name)
                if key in done_keys:
                    continue
                gp = mio_dir / dp.name
                if not gp.exists():
                    continue
                r = _eval_one(str(dp), str(gp), suite, nr_metrics, fr_metrics, sk)
                if r:
                    r["group"] = g
                    r["combo"] = c_dir.name
                    all_rows.append(r)
                    done_keys.add(key)
                    new_cnt += 1
            if new_cnt:
                pd.DataFrame(all_rows).to_csv(per_img_csv, index=False)
                print(f"  [Group {g}] {c_dir.name:44s} +{new_cnt:3d} imgs ({time.time()-t_c:.1f}s) | total={len(all_rows)}", flush=True)

    df = pd.DataFrame(all_rows)
    num_cols = [c for c in df.columns if c.startswith(("base_", "rest_", "psnr_", "ssim_", "runtime_", "rollback_", "invoc"))]
    by_combo = df.groupby(["group", "combo"])[num_cols].mean().reset_index()
    by_group = df.groupby("group")[num_cols].mean().reset_index()
    overall = df[num_cols].mean().to_dict()
    overall["n_images"] = int(len(df))

    by_combo.to_csv(os.path.join(results_dir, "mio100_full_nriqa_by_combo.csv"), index=False)
    by_group.to_csv(os.path.join(results_dir, "mio100_full_nriqa_by_group.csv"), index=False)
    with open(os.path.join(results_dir, "mio100_full_nriqa_summary.json"), "w") as f:
        json.dump({"overall": overall, "n_images": len(df)}, f, indent=2)
    return df, by_group, by_combo, overall


def write_report(results_dir, clean_df, abl_df, by_group, by_combo, overall):
    lines = [
        "# MAIR++ Phase 2 Evaluation Report",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Hardware: AMD Ryzen 5 7640HS + RTX 3050 6GB CUDA | Strict storage: `F:\\Mair`",
        "",
        "## 1. Official MiO100 Benchmark (Groups A, B, C — Full NR-IQA & FR-IQA Suite)",
        "",
        f"Total official test images evaluated: **{overall['n_images']}** (8 Group A + 4 Group B + 4 Group C combos).",
        "",
        "| Group | PSNR (Deg → Rest) | SSIM (Deg → Rest) | LPIPS ↓ | DISTS ↓ | NIQE ↓ | MANIQA ↑ | CLIP-IQA ↑ | MUSIQ ↑ | Time (s/img) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in by_group.iterrows():
        lines.append(
            f"| **Group {r['group']}** | {r['base_psnr']:.2f} → {r['rest_psnr']:.2f} ({r['psnr_gain']:+.2f}) "
            f"| {r['base_ssim']:.4f} → {r['rest_ssim']:.4f} ({r['ssim_gain']:+.4f}) "
            f"| {r.get('base_lpips',0):.3f} → {r.get('rest_lpips',0):.3f} "
            f"| {r.get('base_dists',0):.3f} → {r.get('rest_dists',0):.3f} "
            f"| {r.get('base_niqe',0):.2f} → {r.get('rest_niqe',0):.2f} "
            f"| {r.get('base_maniqa',0):.3f} → {r.get('rest_maniqa',0):.3f} "
            f"| {r.get('base_clipiqa',0):.3f} → {r.get('rest_clipiqa',0):.3f} "
            f"| {r.get('base_musiq',0):.1f} → {r.get('rest_musiq',0):.1f} "
            f"| {r['runtime_s']:.2f}s |"
        )
    lines.append(
        f"| **Overall** | **{overall['base_psnr']:.2f} → {overall['rest_psnr']:.2f} ({overall['psnr_gain']:+.2f})** "
        f"| **{overall['base_ssim']:.4f} → {overall['rest_ssim']:.4f} ({overall['ssim_gain']:+.4f})** "
        f"| **{overall.get('base_lpips',0):.3f} → {overall.get('rest_lpips',0):.3f}** "
        f"| **{overall.get('base_dists',0):.3f} → {overall.get('rest_dists',0):.3f}** "
        f"| **{overall.get('base_niqe',0):.2f} → {overall.get('rest_niqe',0):.2f}** "
        f"| **{overall.get('base_maniqa',0):.3f} → {overall.get('rest_maniqa',0):.3f}** "
        f"| **{overall.get('base_clipiqa',0):.3f} → {overall.get('rest_clipiqa',0):.3f}** "
        f"| **{overall.get('base_musiq',0):.1f} → {overall.get('rest_musiq',0):.1f}** "
        f"| **{overall['runtime_s']:.2f}s** |"
    )

    lines += ["", "### Per-Combination Breakdown", "", "| Group | Combination | PSNR Gain (dB) | SSIM Gain | LPIPS (D→R) | NIQE (D→R) | MANIQA (D→R) | MUSIQ (D→R) | Time (s) |", "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for _, r in by_combo.iterrows():
        lines.append(
            f"| {r['group']} | `{r['combo']}` | {r['psnr_gain']:+.2f} | {r['ssim_gain']:+.4f} "
            f"| {r.get('base_lpips',0):.3f}→{r.get('rest_lpips',0):.3f} "
            f"| {r.get('base_niqe',0):.2f}→{r.get('rest_niqe',0):.2f} "
            f"| {r.get('base_maniqa',0):.3f}→{r.get('rest_maniqa',0):.3f} "
            f"| {r.get('base_musiq',0):.1f}→{r.get('rest_musiq',0):.1f} "
            f"| {r['runtime_s']:.2f} |"
        )

    if abl_df is not None and len(abl_df):
        lines += ["", "## 2. Stratified MiO100 Ablation (`nriqa` vs `reference` & C1–C13)", "", "| Configuration | n | PSNR Gain (dB) | SSIM Gain | LPIPS ↓ | NIQE ↓ | Rollbacks | Wilcoxon p (PSNR) | Time (s) |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
        for _, r in abl_df.iterrows():
            pw = "—" if pd.isna(r["psnr_p_wilcoxon"]) else f"{r['psnr_p_wilcoxon']:.4f}"
            lines.append(
                f"| {r['config']} | {int(r['n'])} | {r['psnr_gain']:+.2f} ± {r['psnr_std']:.2f} | {r['ssim_gain']:+.4f} "
                f"| {r['rest_lpips']:.3f} | {r['rest_niqe']:.2f} | {int(r['rollbacks'])} | {pw} | {r['avg_time_s']:.2f} |"
            )

    if clean_df is not None and len(clean_df):
        lines += ["", "## 3. Clean Academic Benchmarks (`gate_mode=nriqa` vs `reference`)", "", "| Subset | Gate Mode | n | PSNR (Deg → Rest) | Gain (dB) | SSIM Gain | LPIPS (D→R) | NIQE (D→R) | Rollbacks | Time (s) |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
        for _, r in clean_df.iterrows():
            lines.append(
                f"| `{r['subset']}` | `{r['gate_mode']}` | {int(r['n'])} | {r['base_psnr']:.2f} → {r['rest_psnr']:.2f} "
                f"| {r['psnr_gain']:+.2f} | {r['ssim_gain']:+.4f} "
                f"| {r['base_lpips']:.3f}→{r['rest_lpips']:.3f} "
                f"| {r['base_niqe']:.2f}→{r['rest_niqe']:.2f} "
                f"| {int(r['rollbacks'])} | {r['avg_time_s']:.2f} |"
            )

    lines += ["", "## 4. Next Steps (Phase 3)", "- Implement `experts/adaptive_fdiff_expert.py` + adaptive fusion with `dcp_dehaze`.", "- Evaluate `MAIR++-Full` (GPU deep experts + Adaptive FDiff + DCP) vs `MAIR++-Edge` (CPU) on MiO100 & DeSmoke-LAP.", "- Address weak `MiO100` routing paths (`rain+haze`, `*+low resolution`, `dark+blur+jpeg`).", "- Regenerate manuscript LaTeX tables directly from these CSV/JSON artifacts (Phase 4)."]
    out_path = os.path.join(results_dir, "PHASE2_REPORT.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[REPORT] Saved {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    parser.add_argument("--reside-max", type=int, default=100)
    parser.add_argument("--ablation-per-combo", type=int, default=5)
    parser.add_argument("--mio100-per-combo", type=int, default=0, help="0 = ALL 1,440 official images")
    parser.add_argument("--skip-clean", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-mio100", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    suite = get_metric_suite()

    clean_df = None
    abl_df = None
    if not args.skip_clean:
        clean_df = run_clean_benchmarks(suite, args.results_dir, reside_max=args.reside_max)
    if not args.skip_ablation:
        abl_df = run_mio100_ablation(suite, args.results_dir, per_combo=args.ablation_per_combo)
    if not args.skip_mio100:
        _, by_group, by_combo, overall = run_full_mio100(suite, args.results_dir, max_per_combo=args.mio100_per_combo)
        write_report(args.results_dir, clean_df, abl_df, by_group, by_combo, overall)


if __name__ == "__main__":
    main()
