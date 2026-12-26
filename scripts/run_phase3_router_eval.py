"""
MiO100 Evaluation — MAIR++-Full + Learned MobileNetV3 Router
============================================================
Compares MAIR++-Full with our trained 8-class multi-label degradation router
directly against:
  - Phase 2 (Edge classical)
  - Phase 3 v1 / v2 (heuristic detector)
  - AgenticIR (ICLR 2025)
  - Original MAIR (arXiv:2503.09403v2)
"""

import argparse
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
import pandas as pd

from evaluation.no_ref_metrics import get_metric_suite
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr
from scheduler.scheduler import run_three_stage_scheduler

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mio-dir", default=os.path.join(ROOT, "datasets", "MiO100"))
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    parser.add_argument("--max-per-combo", type=int, default=20)
    parser.add_argument("--router-threshold", type=float, default=0.45)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    mio_dir = Path(args.mio_dir)
    per_csv = os.path.join(args.results_dir, "mio100_phase3_router_v2_per_image.csv")
    all_rows, done = [], set()
    if os.path.exists(per_csv):
        all_rows = pd.read_csv(per_csv).to_dict("records")
        done = {(r["group"], r["combo"], r["file"]) for r in all_rows}
        print(f"[RESUME] {len(done)} already done.", flush=True)

    suite = get_metric_suite()
    nr_metrics = ("niqe", "maniqa", "musiq", "clipiqa")
    fr_metrics = ("lpips", "dists")
    sk = {
        "profile": "full",
        "gate_mode": "nriqa",
        "use_memory": False,
        "use_quality_gate": True,
        "use_redetection": False,
        "use_learned_router": True,
        "router_threshold": args.router_threshold,
    }

    for g in ("A", "B", "C"):
        g_dir = mio_dir / f"Group {g}"
        for c_dir in sorted(p for p in g_dir.iterdir() if p.is_dir()):
            files = sorted(c_dir.glob("*.png"))
            if args.max_per_combo > 0:
                files = files[:args.max_per_combo]
            tc = time.time()
            added = 0
            for dp in files:
                key = (g, c_dir.name, dp.name)
                if key in done:
                    continue
                gp = mio_dir / dp.name
                if not gp.exists():
                    continue
                gt = cv2.imread(str(gp))
                deg = cv2.imread(str(dp))
                if gt is None or deg is None:
                    continue
                deg_eval = deg if deg.shape == gt.shape else cv2.resize(deg, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
                base_ssim, base_psnr = compute_ssim_psnr(gt, deg_eval)

                t0 = time.time()
                res = _silent(run_three_stage_scheduler, str(dp), verbose=False, **sk)
                dt = time.time() - t0
                rest_path = res.get("output_path")

                rest_img = deg_eval
                if rest_path and os.path.exists(rest_path):
                    loaded = cv2.imread(rest_path)
                    if loaded is not None:
                        rest_img = loaded if loaded.shape == gt.shape else cv2.resize(loaded, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
                rest_ssim, rest_psnr = compute_ssim_psnr(gt, rest_img)

                row = {
                    "group": g,
                    "combo": c_dir.name,
                    "file": dp.name,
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
                if rest_path and rest_path != str(dp) and os.path.exists(rest_path):
                    try:
                        os.remove(rest_path)
                    except OSError:
                        pass
                all_rows.append(row)
                done.add(key)
                added += 1
            if added:
                pd.DataFrame(all_rows).to_csv(per_csv, index=False)
                df_c = pd.DataFrame([x for x in all_rows if x["group"] == g and x["combo"] == c_dir.name])
                top_exp = df_c["experts_used"].fillna("NONE").value_counts().index[0]
                print(
                    f"[G{g}] {c_dir.name:42s} +{added:2d} | {df_c['base_psnr'].mean():5.2f}->{df_c['rest_psnr'].mean():5.2f} ({df_c['psnr_gain'].mean():+.2f}) "
                    f"| SSIM {df_c['rest_ssim'].mean():.4f} | LPIPS {df_c['rest_lpips'].mean():.3f} | MUSIQ {df_c['rest_musiq'].mean():.1f} | {time.time()-tc:.1f}s | top={top_exp}",
                    flush=True,
                )

    df = pd.DataFrame(all_rows)
    num_cols = [c for c in df.columns if c.startswith(("base_", "rest_", "psnr_", "ssim_", "runtime_", "rollback_", "invoc"))]
    by_combo = df.groupby(["group", "combo"])[num_cols].mean().reset_index()
    by_group = df.groupby("group")[num_cols].mean().reset_index()
    overall = df[num_cols].mean().to_dict()
    overall["n_images"] = int(len(df))

    by_combo.to_csv(os.path.join(args.results_dir, "mio100_phase3_router_v2_by_combo.csv"), index=False)
    by_group.to_csv(os.path.join(args.results_dir, "mio100_phase3_router_v2_by_group.csv"), index=False)
    with open(os.path.join(args.results_dir, "mio100_phase3_router_v2_summary.json"), "w") as f:
        json.dump({"overall": overall, "n_images": len(df), "router_threshold": args.router_threshold}, f, indent=2)

    lines = [
        "# MAIR++ Phase 3 (Learned Router) vs Original MAIR (`arXiv:2503.09403v2`)",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Router threshold: `{args.router_threshold}` | Strict storage: `F:\\Mair`",
        "",
        "| Group | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MANIQA ↑ | CLIP-IQA ↑ | MUSIQ ↑ | Time/img |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in by_group.iterrows():
        g = r["group"]
        ag, om = AGENTIC_IR[g], ORIG_MAIR[g]
        lines.append(f"| **{g}** | AgenticIR *(ICLR 2025)* | {ag['psnr']:.2f} | {ag['ssim']:.4f} | {ag['lpips']:.3f} | {ag['maniqa']:.3f} | {ag['clipiqa']:.3f} | {ag['musiq']:.1f} | 63.04s |")
        lines.append(f"| **{g}** | Original MAIR *(arXiv:2503.09403v2)* | {om['psnr']:.2f} | {om['ssim']:.4f} | {om['lpips']:.3f} | {om['maniqa']:.3f} | {om['clipiqa']:.3f} | {om['musiq']:.1f} | 35.42s |")
        lines.append(
            f"| **{g}** | **MAIR++ Full + Learned Router** | **{r['rest_psnr']:.2f}** *(Δ{r['rest_psnr']-om['psnr']:+.2f})* "
            f"| **{r['rest_ssim']:.4f}** *(Δ{r['rest_ssim']-om['ssim']:+.4f})* "
            f"| **{r['rest_lpips']:.3f}** | **{r['rest_maniqa']:.3f}** | **{r['rest_clipiqa']:.3f}** | **{r['rest_musiq']:.1f}** | **{r['runtime_s']:.2f}s** |"
        )
    lines += ["", "### Per-Combination Breakdown", "", "| G | Combo | PSNR (D→R) | Gain | SSIM | LPIPS ↓ | NIQE ↓ | MANIQA | MUSIQ | Time (s) |", "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for _, r in by_combo.iterrows():
        lines.append(f"| {r['group']} | `{r['combo']}` | {r['base_psnr']:.2f}→{r['rest_psnr']:.2f} | {r['psnr_gain']:+.2f} | {r['rest_ssim']:.4f} | {r['rest_lpips']:.3f} | {r['rest_niqe']:.2f} | {r['rest_maniqa']:.3f} | {r['rest_musiq']:.1f} | {r['runtime_s']:.2f} |")
    out_md = os.path.join(args.results_dir, "PHASE3_ROUTER_V2_REPORT.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[REPORT] Saved {out_md}", flush=True)


if __name__ == "__main__":
    main()
