"""
Phase 3 Evaluation Suite — MAIR++-Full vs Original MAIR (arXiv:2503.09403v2)
============================================================================
1. Official MiO100 (same 20/combo = 320 stratified split as Phase 2,
   resumable to all 1,440 images!) with MAIR++-Full (`profile="full"`,
   `gate_mode="nriqa"`):
     PSNR, SSIM, LPIPS, DISTS, NIQE, MANIQA, CLIP-IQA, MUSIQ, runtime
2. Dehazing / Laparoscopic Smoke Ablation:
     DCP only vs Adaptive FDiff only vs Adaptive FDiff + DCP Fusion
     - RESIDE-Indoor (n=100) & RESIDE-Outdoor (n=100)
     - Real DeSmoke-LAP (n=200 random frames, NR-IQA: BRISQUE & NIQE)
3. Clean academic benchmarks (`BSD68_s25`, `BSD68_s30`, `Set14_s25`,
   `Kodak24_s25`, `Kodak24_q10`, `Kodak24_q20`, `JPEG29_proxy_q10`,
   `JPEG29_proxy_q20`) with MAIR++-Full!
4. Writes `results/PHASE3_REPORT.md` comparing:
     Phase 2 (MAIR++-Edge) vs Phase 3 (MAIR++-Full) vs AgenticIR vs Original MAIR!
"""

import argparse
import glob
import io
import json
import os
import random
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

from evaluation.no_ref_metrics import get_metric_suite
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr
from experts.adaptive_fdiff_expert import restore_adaptive_fdiff_only, restore_adaptive_fdiff_dcp
from experts.dehaze_expert import restore_dcp
from scheduler.scheduler import run_three_stage_scheduler


# Published Table 2 & Table 5 from Jiang et al., arXiv:2503.09403v2
ORIG_MAIR = {
    "A": {"psnr": 21.02, "ssim": 0.6715, "lpips": 0.2963, "maniqa": 0.3330, "clipiqa": 0.4751, "musiq": 59.19},
    "B": {"psnr": 20.92, "ssim": 0.7004, "lpips": 0.2788, "maniqa": 0.3544, "clipiqa": 0.5084, "musiq": 60.98},
    "C": {"psnr": 19.42, "ssim": 0.5544, "lpips": 0.4142, "maniqa": 0.2798, "clipiqa": 0.4239, "musiq": 51.36},
}
AGENTIC_IR = {
    "A": {"psnr": 21.04, "ssim": 0.6818, "lpips": 0.3148, "maniqa": 0.3071, "clipiqa": 0.4474, "musiq": 56.88},
    "B": {"psnr": 20.55, "ssim": 0.7009, "lpips": 0.3072, "maniqa": 0.3204, "clipiqa": 0.4648, "musiq": 57.57},
    "C": {"psnr": 18.82, "ssim": 0.5474, "lpips": 0.4493, "maniqa": 0.2698, "clipiqa": 0.3948, "musiq": 48.68},
}


def _silent(fn, *args, **kwargs):
    buf = io.StringIO()
    with redirect_stdout(buf):
        return fn(*args, **kwargs)


def _eval_one(deg_path, gt_path, suite, nr_metrics, fr_metrics, sk):
    gt = cv2.imread(deg_path if gt_path is None else gt_path)
    deg = cv2.imread(deg_path)
    if gt is None or deg is None:
        return None
    deg_eval = deg if deg.shape == gt.shape else cv2.resize(deg, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
    base_ssim, base_psnr = compute_ssim_psnr(gt, deg_eval)

    t0 = time.time()
    res = _silent(run_three_stage_scheduler, deg_path, verbose=False, **sk)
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


def run_mio100_full(suite, results_dir, max_per_combo=20):
    print(f"\n=== [1/3] MiO100 — MAIR++-Full (max_per_combo={max_per_combo}) ===", flush=True)
    mio_dir = Path(ROOT) / "datasets" / "MiO100"
    per_csv = os.path.join(results_dir, "mio100_phase3_full_per_image.csv")
    all_rows, done = [], set()
    if os.path.exists(per_csv):
        all_rows = pd.read_csv(per_csv).to_dict("records")
        done = {(r["group"], r["combo"], r["file"]) for r in all_rows}
        print(f"  [RESUME] {len(done)} already done.", flush=True)

    nr_metrics = ("niqe", "maniqa", "musiq", "clipiqa")
    fr_metrics = ("lpips", "dists")
    sk = {"profile": "full", "gate_mode": "nriqa", "use_memory": True, "use_quality_gate": True, "use_redetection": True}

    for g in ("A", "B", "C"):
        g_dir = mio_dir / f"Group {g}"
        for c_dir in sorted(p for p in g_dir.iterdir() if p.is_dir()):
            files = sorted(c_dir.glob("*.png"))
            if max_per_combo > 0:
                files = files[:max_per_combo]
            tc = time.time()
            added = 0
            for dp in files:
                key = (g, c_dir.name, dp.name)
                if key in done:
                    continue
                gp = mio_dir / dp.name
                if not gp.exists():
                    continue
                r = _eval_one(str(dp), str(gp), suite, nr_metrics, fr_metrics, sk)
                if r:
                    r["group"] = g
                    r["combo"] = c_dir.name
                    all_rows.append(r)
                    done.add(key)
                    added += 1
            if added:
                pd.DataFrame(all_rows).to_csv(per_csv, index=False)
                df_c = pd.DataFrame([x for x in all_rows if x["group"] == g and x["combo"] == c_dir.name])
                print(
                    f"  [G{g}] {c_dir.name:42s} +{added:2d} | PSNR {df_c['base_psnr'].mean():5.2f}->{df_c['rest_psnr'].mean():5.2f} ({df_c['psnr_gain'].mean():+.2f}) "
                    f"| SSIM {df_c['rest_ssim'].mean():.4f} | LPIPS {df_c['rest_lpips'].mean():.3f} | MUSIQ {df_c['rest_musiq'].mean():.1f} | {time.time()-tc:.1f}s",
                    flush=True,
                )

    df = pd.DataFrame(all_rows)
    num_cols = [c for c in df.columns if c.startswith(("base_", "rest_", "psnr_", "ssim_", "runtime_", "rollback_", "invoc"))]
    by_combo = df.groupby(["group", "combo"])[num_cols].mean().reset_index()
    by_group = df.groupby("group")[num_cols].mean().reset_index()
    overall = df[num_cols].mean().to_dict()
    overall["n_images"] = int(len(df))

    by_combo.to_csv(os.path.join(results_dir, "mio100_phase3_full_by_combo.csv"), index=False)
    by_group.to_csv(os.path.join(results_dir, "mio100_phase3_full_by_group.csv"), index=False)
    with open(os.path.join(results_dir, "mio100_phase3_full_summary.json"), "w") as f:
        json.dump({"overall": overall, "n_images": len(df)}, f, indent=2)
    return by_group, by_combo, overall


def run_fdiff_ablation(suite, results_dir, reside_max=100, desmoke_max=200):
    print("\n=== [2/3] ADAPTIVE FDiff + DCP FUSION ABLATION (RESIDE & DeSmoke-LAP) ===", flush=True)
    experts = [
        ("DCP Only", restore_dcp),
        ("Adaptive FDiff Only", restore_adaptive_fdiff_only),
        ("Adaptive FDiff + DCP", restore_adaptive_fdiff_dcp),
    ]
    rows = []

    # RESIDE Indoor/Outdoor (paired)
    for sub in ("indoor", "outdoor"):
        h_dir = os.path.join(ROOT, "datasets", "RESIDE", sub, "hazy")
        g_dir = os.path.join(ROOT, "datasets", "RESIDE", sub, "ground_truth")
        h_files = sorted(glob.glob(os.path.join(h_dir, "*.*")))[:reside_max]
        for ename, efn in experts:
            bp, rp, bs, rs, ts = [], [], [], [], []
            for fp in h_files:
                base_id = os.path.basename(fp).split("_")[0].split(".")[0]
                gp = os.path.join(g_dir, f"{base_id}.png")
                if not os.path.exists(gp):
                    gp = os.path.join(g_dir, os.path.basename(fp))
                if not os.path.exists(gp):
                    continue
                deg, gt = cv2.imread(fp), cv2.imread(gp)
                if deg is None or gt is None:
                    continue
                if deg.shape != gt.shape:
                    deg = cv2.resize(deg, (gt.shape[1], gt.shape[0]))
                s0, p0 = compute_ssim_psnr(gt, deg)
                t0 = time.time()
                out_p = _silent(efn, fp)
                ts.append(time.time() - t0)
                if out_p and os.path.exists(out_p):
                    out_im = cv2.imread(out_p)
                    if out_im.shape != gt.shape:
                        out_im = cv2.resize(out_im, (gt.shape[1], gt.shape[0]))
                    s1, p1 = compute_ssim_psnr(gt, out_im)
                    try:
                        os.remove(out_p)
                    except OSError:
                        pass
                else:
                    s1, p1 = s0, p0
                bp.append(p0); rp.append(p1); bs.append(s0); rs.append(s1)
            r = {
                "dataset": f"RESIDE_{sub}", "expert": ename, "n": len(bp),
                "base_psnr": round(float(np.mean(bp)), 3), "rest_psnr": round(float(np.mean(rp)), 3),
                "psnr_gain": round(float(np.mean(rp) - np.mean(bp)), 3),
                "base_ssim": round(float(np.mean(bs)), 4), "rest_ssim": round(float(np.mean(rs)), 4),
                "ssim_gain": round(float(np.mean(rs) - np.mean(bs)), 4),
                "avg_time_s": round(float(np.mean(ts)), 3),
            }
            rows.append(r)
            print(f"  [{r['dataset']:14s}] {ename:22s} n={r['n']:3d} | PSNR {r['base_psnr']:.2f}->{r['rest_psnr']:.2f} ({r['psnr_gain']:+.2f}) | SSIM {r['ssim_gain']:+.4f} | {r['avg_time_s']:.3f}s", flush=True)

    # Real DeSmoke-LAP (unpaired NR-IQA: BRISQUE & NIQE)
    lap_root = os.path.join(ROOT, "datasets", "DeSmoke-LAP dataset")
    smoke_imgs = []
    for dp, _, fns in os.walk(lap_root):
        if "smoke" in dp.lower() and "clear" not in dp.lower():
            for fn in fns:
                if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                    smoke_imgs.append(os.path.join(dp, fn))
    random.Random(42).shuffle(smoke_imgs)
    smoke_imgs = sorted(smoke_imgs[:desmoke_max])
    if smoke_imgs:
        for ename, efn in experts:
            b_niqe, r_niqe, b_bris, r_bris, ts = [], [], [], [], []
            for fp in smoke_imgs:
                t0 = time.time()
                out_p = _silent(efn, fp)
                ts.append(time.time() - t0)
                if not (out_p and os.path.exists(out_p)):
                    continue
                n0 = suite.score_one("niqe", fp); n1 = suite.score_one("niqe", out_p)
                b0 = suite.score_one("brisque", fp); b1 = suite.score_one("brisque", out_p)
                if n0 is not None and n1 is not None:
                    b_niqe.append(n0); r_niqe.append(n1)
                if b0 is not None and b1 is not None:
                    b_bris.append(b0); r_bris.append(b1)
                try:
                    os.remove(out_p)
                except OSError:
                    pass
            r = {
                "dataset": "DeSmoke-LAP", "expert": ename, "n": len(b_niqe),
                "base_niqe": round(float(np.mean(b_niqe)), 3) if b_niqe else None,
                "rest_niqe": round(float(np.mean(r_niqe)), 3) if r_niqe else None,
                "base_brisque": round(float(np.mean(b_bris)), 3) if b_bris else None,
                "rest_brisque": round(float(np.mean(r_bris)), 3) if r_bris else None,
                "avg_time_s": round(float(np.mean(ts)), 3) if ts else 0.0,
            }
            rows.append(r)
            print(f"  [DeSmoke-LAP   ] {ename:22s} n={r['n']:3d} | NIQE {r['base_niqe']}->{r['rest_niqe']} | BRISQUE {r['base_brisque']}->{r['rest_brisque']} | {r['avg_time_s']:.3f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "phase3_fdiff_ablation.csv"), index=False)
    return df


def run_clean_full(suite, results_dir):
    print("\n=== [3/3] CLEAN BENCHMARKS — MAIR++-Full ===", flush=True)
    clean_root = os.path.join(ROOT, "datasets", "clean_benchmarks")
    sk = {"profile": "full", "gate_mode": "nriqa", "use_memory": False, "use_redetection": True, "use_quality_gate": True}
    rows = []
    for sub in ("BSD68_s25", "BSD68_s30", "Set14_s25", "Kodak24_s25", "Kodak24_q10", "Kodak24_q20", "JPEG29_proxy_q10", "JPEG29_proxy_q20"):
        deg_dir = os.path.join(clean_root, sub, "degraded")
        gt_dir = os.path.join(clean_root, sub, "ground_truth")
        files = sorted(glob.glob(os.path.join(deg_dir, "*.png")))
        srows = []
        for fp in files:
            gp = os.path.join(gt_dir, os.path.basename(fp))
            if not os.path.exists(gp):
                continue
            r = _eval_one(fp, gp, suite, ("niqe",), ("lpips",), sk)
            if r:
                srows.append(r)
        if srows:
            df_s = pd.DataFrame(srows)
            rec = {
                "subset": sub, "n": len(df_s),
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
            }
            rows.append(rec)
            print(f"  {sub:18s} n={rec['n']:2d} | PSNR {rec['base_psnr']:5.2f}->{rec['rest_psnr']:5.2f} ({rec['psnr_gain']:+.2f}) | SSIM {rec['rest_ssim']:.4f} ({rec['ssim_gain']:+.4f}) | LPIPS {rec['rest_lpips']:.3f} | {rec['avg_time_s']:.2f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "phase3_clean_full_summary.csv"), index=False)
    return df


def write_report(results_dir, by_group, by_combo, overall, fdiff_df, clean_df):
    p2_path = os.path.join(results_dir, "mio100_full_nriqa_by_group.csv")
    p2 = pd.read_csv(p2_path).set_index("group") if os.path.exists(p2_path) else None

    lines = [
        "# MAIR++ Phase 3 Report — Full SOTA-Parity vs Original MAIR (`arXiv:2503.09403v2`)",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Hardware: RTX 3050 6GB CUDA | Strict storage: `F:\\Mair`",
        "",
        "## 1. Official MiO100 — Phase 2 vs Phase 3 vs AgenticIR vs Original MAIR",
        "",
        "| Group | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MANIQA ↑ | CLIP-IQA ↑ | MUSIQ ↑ | Time/img |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in by_group.iterrows():
        g = r["group"]
        if p2 is not None and g in p2.index:
            q = p2.loc[g]
            lines.append(f"| **{g}** | MAIR++ Phase 2 *(Edge)* | {q['rest_psnr']:.2f} | {q['rest_ssim']:.4f} | {q['rest_lpips']:.3f} | {q['rest_maniqa']:.3f} | {q['rest_clipiqa']:.3f} | {q['rest_musiq']:.1f} | {q['runtime_s']:.2f}s |")
        ag = AGENTIC_IR[g]
        om = ORIG_MAIR[g]
        lines.append(f"| **{g}** | AgenticIR *(ICLR 2025)* | {ag['psnr']:.2f} | {ag['ssim']:.4f} | {ag['lpips']:.3f} | {ag['maniqa']:.3f} | {ag['clipiqa']:.3f} | {ag['musiq']:.1f} | 63.04s |")
        lines.append(f"| **{g}** | Original MAIR *(arXiv:2503.09403v2)* | {om['psnr']:.2f} | {om['ssim']:.4f} | {om['lpips']:.3f} | {om['maniqa']:.3f} | {om['clipiqa']:.3f} | {om['musiq']:.1f} | 35.42s |")
        lines.append(f"| **{g}** | **MAIR++ Phase 3 *(Full, ours)*** | **{r['rest_psnr']:.2f}** *(Δ{r['rest_psnr']-om['psnr']:+.2f})* | **{r['rest_ssim']:.4f}** *(Δ{r['rest_ssim']-om['ssim']:+.4f})* | **{r['rest_lpips']:.3f}** | **{r['rest_maniqa']:.3f}** | **{r['rest_clipiqa']:.3f}** | **{r['rest_musiq']:.1f}** | **{r['runtime_s']:.2f}s** |")

    lines += ["", "### Per-Combination Breakdown (MAIR++-Full)", "", "| G | Combo | PSNR (D→R) | Gain | SSIM | LPIPS ↓ | NIQE ↓ | MANIQA | MUSIQ | Time (s) |", "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for _, r in by_combo.iterrows():
        lines.append(f"| {r['group']} | `{r['combo']}` | {r['base_psnr']:.2f}→{r['rest_psnr']:.2f} | {r['psnr_gain']:+.2f} | {r['rest_ssim']:.4f} | {r['rest_lpips']:.3f} | {r['rest_niqe']:.2f} | {r['rest_maniqa']:.3f} | {r['rest_musiq']:.1f} | {r['runtime_s']:.2f} |")

    if fdiff_df is not None and len(fdiff_df):
        lines += ["", "## 2. Adaptive FDiff + DCP Fusion Ablation (Haze & Laparoscopic Smoke)", "", "| Dataset | Expert | n | PSNR (D→R) | Gain | SSIM Gain | NIQE (D→R) | BRISQUE (D→R) | Time (s) |", "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
        for _, r in fdiff_df.iterrows():
            p_str = f"{r['base_psnr']:.2f}→{r['rest_psnr']:.2f}" if pd.notna(r.get("base_psnr")) else "—"
            g_str = f"{r['psnr_gain']:+.2f}" if pd.notna(r.get("psnr_gain")) else "—"
            s_str = f"{r['ssim_gain']:+.4f}" if pd.notna(r.get("ssim_gain")) else "—"
            n_str = f"{r['base_niqe']:.2f}→{r['rest_niqe']:.2f}" if pd.notna(r.get("base_niqe")) else "—"
            b_str = f"{r['base_brisque']:.2f}→{r['rest_brisque']:.2f}" if pd.notna(r.get("base_brisque")) else "—"
            lines.append(f"| `{r['dataset']}` | {r['expert']} | {int(r['n'])} | {p_str} | {g_str} | {s_str} | {n_str} | {b_str} | {r['avg_time_s']:.3f} |")

    if clean_df is not None and len(clean_df):
        lines += ["", "## 3. Clean Academic Benchmarks — MAIR++-Full", "", "| Subset | n | PSNR (D→R) | Gain (dB) | SSIM (Rest) | SSIM Gain | LPIPS (D→R) | NIQE (D→R) | Time (s) |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
        for _, r in clean_df.iterrows():
            lines.append(f"| `{r['subset']}` | {int(r['n'])} | {r['base_psnr']:.2f}→{r['rest_psnr']:.2f} | {r['psnr_gain']:+.2f} | {r['rest_ssim']:.4f} | {r['ssim_gain']:+.4f} | {r['base_lpips']:.3f}→{r['rest_lpips']:.3f} | {r['base_niqe']:.2f}→{r['rest_niqe']:.2f} | {r['avg_time_s']:.2f} |")

    out_path = os.path.join(results_dir, "PHASE3_REPORT.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[REPORT] Saved {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    parser.add_argument("--mio100-per-combo", type=int, default=20)
    parser.add_argument("--reside-max", type=int, default=100)
    parser.add_argument("--desmoke-max", type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    suite = get_metric_suite()
    by_group, by_combo, overall = run_mio100_full(suite, args.results_dir, max_per_combo=args.mio100_per_combo)
    fdiff_df = run_fdiff_ablation(suite, args.results_dir, reside_max=args.reside_max, desmoke_max=args.desmoke_max)
    clean_df = run_clean_full(suite, args.results_dir)
    write_report(args.results_dir, by_group, by_combo, overall, fdiff_df, clean_df)


if __name__ == "__main__":
    main()
