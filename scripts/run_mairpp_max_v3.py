"""
MAIR++-Max v3 — Dual-Expert Stage-3 Lowlight (Zero-DCE vs Retinexformer-FiveK)
==============================================================================
Keeps MAIR++-Max v2 (`b78dfa5`) completely untouched! Adds ONLY verified winner:
  - Stage-3 `lowlight` dual-expert arbitration: `zerodce_nn` (~0.2s) vs
    `retinexformer_fivek` (~0.1s), picked per image by consensus NR-IQA!
  - Calibrated `lowlight` threshold (0.45 with strict `meanY < 75.0` physics guard)
  - Supports `--max-per-combo 0` for FULL 1,440 official MiO100 evaluation!

Outputs: `results/mio100_mairpp_max_v3_*` & `results/MAIRPP_MAX_V3_REPORT.md`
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

import scripts.run_mairpp_max_eval as mmax
from experts._specialists_v3_runner import run_retinexformer
from evaluation.no_ref_metrics import get_metric_suite
from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr

THRESHOLDS_V3 = {
    "jpeg": 0.45,
    "denoise": 0.30,
    "sr": 0.45,
    "motion_blur": 0.40,
    "defocus_blur": 0.45,
    "rain": 0.55,
    "haze": 0.38,
    "lowlight": 0.45,
}


def run_one_v3(suite, img_path: str, tmp_dir: str, dark_cutoff: float = 75.0, flip_tta_rf: bool = False):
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
        if scores.get(t, 0.0) >= THRESHOLDS_V3[t]:
            tasks.append(t)
    if "sr" in tasks and "defocus_blur" in tasks:
        tasks.remove("defocus_blur")

    experts_used = []
    rollbacks = 0
    invocations = 0
    cur_cons = mmax._consensus(suite, cur_img)
    cur_y = mean_y0

    for idx, task in enumerate(tasks):
        candidates = []
        if task == "sr":
            invocations += 1
            use_classical = scores.get("motion_blur", 0.0) >= scores.get("defocus_blur", 0.0) and scores.get("motion_blur", 0.0) >= 0.25
            if use_classical and os.path.exists(mmax.CLASSICAL_SR_PATH):
                candidates.append(("swinir_classical_sr", mmax.run_swinir_classical_sr_x4(cur_img, mmax.CLASSICAL_SR_PATH)))
            else:
                candidates.append(("swinir_real_sr_psnr", mmax.run_swinir_real_sr_x4(cur_img, mmax.REAL_SR_PATH)))
        elif task == "haze":
            invocations += 1
            fd = mmax._run_reg_expert("adaptive_fdiff_dcp", cur_path, img_path)
            if fd is not None:
                candidates.append(("adaptive_fdiff_dcp", fd))
            invocations += 1
            mc = mmax.run_moce_ir_cdd11(cur_img, tile=256)
            if mc is not None:
                candidates.append(("moce_ir_cdd11", mc))
        elif task == "lowlight":
            invocations += 1
            zd = mmax._run_reg_expert("zerodce_nn", cur_path, img_path)
            if zd is not None:
                candidates.append(("zerodce_nn", zd))
            invocations += 1
            rf = run_retinexformer(cur_img, variant="fivek", flip_tta=flip_tta_rf)
            if rf is not None:
                candidates.append(("retinexformer_fivek", rf))
        elif task == "jpeg":
            invocations += 1
            im = mmax._run_reg_expert("fbcnn_jpeg", cur_path, img_path)
            if im is not None:
                candidates.append(("fbcnn_jpeg", im))
        elif task == "denoise":
            invocations += 1
            im = mmax._run_reg_expert("restormer_denoise", cur_path, img_path)
            if im is not None:
                candidates.append(("restormer_denoise", im))
        elif task == "motion_blur":
            invocations += 1
            im = mmax._run_reg_expert("restormer_motion_deblur", cur_path, img_path)
            if im is not None:
                candidates.append(("restormer_motion_deblur", im))
        elif task == "defocus_blur":
            invocations += 1
            im = mmax._run_reg_expert("restormer_defocus_deblur", cur_path, img_path)
            if im is not None:
                candidates.append(("restormer_defocus_deblur", im))
        elif task == "rain":
            invocations += 1
            im = mmax._run_reg_expert("restormer_derain", cur_path, img_path)
            if im is not None:
                candidates.append(("restormer_derain", im))

        if not candidates:
            continue

        if task == "sr":
            c_h, c_w = candidates[0][1].shape[:2]
            ref_img = cv2.resize(cur_img, (c_w, c_h), interpolation=cv2.INTER_CUBIC)
            pre_s = mmax._consensus(suite, ref_img)
            pre_y = mmax._mean_luma(ref_img)
        else:
            pre_s = cur_cons
            pre_y = cur_y

        is_flat_deblur = task in ("motion_blur", "defocus_blur") and mmax._lap_var(cur_img) < 25.0
        floor = 0.99 if is_flat_deblur else (0.94 if task in ("haze", "lowlight") else 0.97)
        min_agree = 3 if is_flat_deblur else 2
        drift_cap = None if task in ("haze", "lowlight") else 10.0

        best_k, best_img, best_s = None, None, None
        for ck, cimg in candidates:
            if task != "sr" and cimg.shape != cur_img.shape:
                cimg = cv2.resize(cimg, (cur_img.shape[1], cur_img.shape[0]), interpolation=cv2.INTER_CUBIC)
            if drift_cap is not None and abs(mmax._mean_luma(cimg) - pre_y) > drift_cap:
                continue
            post_s = mmax._consensus(suite, cimg)
            ratio = post_s["comp"] / max(pre_s["comp"], 1e-4)
            if ratio < floor or mmax._agree(pre_s, post_s) < min_agree:
                continue
            if best_s is None or post_s["comp"] > best_s["comp"]:
                best_k, best_img, best_s = ck, cimg, post_s

        if best_img is None:
            rollbacks += 1
            continue

        tmp_p = os.path.join(tmp_dir, f"v3_step_{idx}.png")
        cv2.imwrite(tmp_p, best_img)
        cur_img, cur_path, cur_cons, cur_y = best_img, tmp_p, best_s, mmax._mean_luma(best_img)
        experts_used.append(best_k)

    return cur_img, cur_cons, {
        "primary_detected": det.get("primary", ""),
        "experts_used": "|".join(experts_used),
        "rollback_count": int(rollbacks),
        "invocations": int(invocations),
        "runtime_s": float(time.time() - t0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mio-dir", default=os.path.join(ROOT, "datasets", "MiO100"))
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    parser.add_argument("--max-per-combo", type=int, default=20)
    parser.add_argument("--dark-cutoff", type=float, default=75.0)
    parser.add_argument("--dark-only", action="store_true", help="Re-run only the 4 dark combos and merge with Max v2")
    parser.add_argument("--tag", default="mairpp_max_v3")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    tmp_dir = os.path.join(ROOT, "outputs", f"{args.tag}_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    suite = get_metric_suite()
    mio_dir = Path(args.mio_dir)

    dark_combos = {
        ("A", "dark+noise"),
        ("A", "motion blur+dark"),
        ("B", "rain+dark"),
        ("C", "dark+defocus blur+jpeg compression artifact"),
    }

    per_csv = os.path.join(args.results_dir, f"mio100_{args.tag}_per_image.csv")
    if args.dark_only:
        base_v2 = pd.read_csv(os.path.join(args.results_dir, "mio100_mairpp_max_v2_per_image.csv"))
        # Only drop the 4 dark combos; keep the other 12 untouched!
        all_rows = base_v2[~base_v2.apply(lambda r: (r["group"], r["combo"]) in dark_combos, axis=1)].to_dict("records")
        done = {(r["group"], r["combo"], r["file"]) for r in all_rows}
        print(f"[DARK-ONLY] Reusing {len(all_rows)} non-dark rows from Max v2.", flush=True)
    else:
        all_rows, done = [], set()
        if os.path.exists(per_csv):
            all_rows = pd.read_csv(per_csv).to_dict("records")
            done = {(r["group"], r["combo"], r["file"]) for r in all_rows}
            print(f"[RESUME] {len(done)} already done.", flush=True)

    for g in ("A", "B", "C"):
        g_dir = mio_dir / f"Group {g}"
        for c_dir in sorted(p for p in g_dir.iterdir() if p.is_dir()):
            if args.dark_only and (g, c_dir.name) not in dark_combos:
                continue
            files = sorted(c_dir.glob("*.png"))
            if args.max_per_combo > 0:
                files = files[: args.max_per_combo]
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
                rest_img, rest_cons, meta = run_one_v3(suite, str(dp), tmp_dir, dark_cutoff=args.dark_cutoff)
                rest_eval = rest_img if rest_img.shape == gt.shape else cv2.resize(rest_img, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
                if rest_img.shape != gt.shape:
                    rest_cons = mmax._consensus(suite, rest_eval)
                rest_ssim, rest_psnr = compute_ssim_psnr(gt, rest_eval)
                all_rows.append({
                    "group": g, "combo": c_dir.name, "file": dp.name,
                    "base_psnr": float(base_psnr), "rest_psnr": float(rest_psnr),
                    "psnr_gain": float(rest_psnr - base_psnr),
                    "base_ssim": float(base_ssim), "rest_ssim": float(rest_ssim),
                    "ssim_gain": float(rest_ssim - base_ssim),
                    "runtime_s": meta["runtime_s"],
                    "primary_detected": meta["primary_detected"],
                    "experts_used": meta["experts_used"],
                    "rollback_count": meta["rollback_count"],
                    "invocations": meta["invocations"],
                    "base_lpips": suite.score_one("lpips", deg_eval, gt),
                    "rest_lpips": suite.score_one("lpips", rest_eval, gt),
                    "base_dists": suite.score_one("dists", deg_eval, gt),
                    "rest_dists": suite.score_one("dists", rest_eval, gt),
                    "rest_niqe": rest_cons["niqe"],
                    "rest_maniqa": rest_cons["maniqa"],
                    "rest_musiq": rest_cons["musiq"],
                    "rest_clipiqa": rest_cons["clipiqa"],
                })
                done.add(key)
                added += 1
            if added:
                pd.DataFrame(all_rows).to_csv(per_csv, index=False)
                df_c = pd.DataFrame([x for x in all_rows if x["group"] == g and x["combo"] == c_dir.name])
                top_exp = df_c["experts_used"].fillna("NONE").value_counts().index[0]
                print(
                    f"[G{g}] {c_dir.name:45s} +{added:2d} | {df_c.base_psnr.mean():5.2f}->{df_c.rest_psnr.mean():5.2f} ({df_c.psnr_gain.mean():+.2f}) "
                    f"| SSIM {df_c.rest_ssim.mean():.4f} | LPIPS {df_c.rest_lpips.mean():.3f} | MUSIQ {df_c.rest_musiq.mean():.1f} | {time.time()-tc:.1f}s | top={top_exp}",
                    flush=True,
                )

    df = pd.DataFrame(all_rows)
    num = [c for c in df.columns if c.startswith(("base_", "rest_", "psnr_", "ssim_", "runtime_", "rollback_", "invoc"))]
    bc = df.groupby(["group", "combo"])[num].mean().reset_index()
    bg = df.groupby("group")[num].mean().reset_index()
    bc.to_csv(os.path.join(args.results_dir, f"mio100_{args.tag}_by_combo.csv"), index=False)
    bg.to_csv(os.path.join(args.results_dir, f"mio100_{args.tag}_by_group.csv"), index=False)
    ov = df[num].mean().to_dict()
    ov["n_images"] = int(len(df))
    ov["pos_combos"] = int((bc["psnr_gain"] > 0).sum())
    with open(os.path.join(args.results_dir, f"mio100_{args.tag}_summary.json"), "w") as f:
        json.dump({"overall": ov, "thresholds": THRESHOLDS_V3, "dark_cutoff": args.dark_cutoff}, f, indent=2)

    lines = [
        f"# MAIR++-Max v3 (`{args.tag}`, n={len(df)}) vs Original MAIR & AgenticIR",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | **Dual Lowlight (Zero-DCE vs Retinexformer-FiveK)** + **Dual Haze (FDiff+DCP vs MoCE-IR CDD11)** + **Blur-Aware SR**",
        "",
        "| Group | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MANIQA ↑ | CLIP-IQA ↑ | MUSIQ ↑ |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in bg.iterrows():
        g = r["group"]; om = mmax.ORIG_MAIR[g]; ag = mmax.AGENTIC_IR[g]
        lines.append(f"| **{g}** | AgenticIR *(ICLR 2025, LLM)* | {ag['psnr']:.2f} | {ag['ssim']:.4f} | {ag['lpips']:.3f} | {ag['maniqa']:.3f} | {ag['clipiqa']:.3f} | {ag['musiq']:.1f} |")
        lines.append(f"| **{g}** | Original MAIR *(arXiv:2503.09403v2, LLM)* | {om['psnr']:.2f} | {om['ssim']:.4f} | {om['lpips']:.3f} | {om['maniqa']:.3f} | {om['clipiqa']:.3f} | {om['musiq']:.1f} |")
        lines.append(
            f"| **{g}** | **MAIR++-Max v3 *(ours, \\$0 API)*** | **{r.rest_psnr:.2f}** *(Δ{r.rest_psnr-om['psnr']:+.2f})* "
            f"| **{r.rest_ssim:.4f}** *(Δ{r.rest_ssim-om['ssim']:+.4f})* "
            f"| **{r.rest_lpips:.3f}** | **{r.rest_maniqa:.3f}** | **{r.rest_clipiqa:.3f}** | **{r.rest_musiq:.1f}** |"
        )
    lines += ["", "### Per-Combination Breakdown", "", "| G | Combo | PSNR (D→R) | Gain | SSIM | LPIPS ↓ | NIQE ↓ | MANIQA | MUSIQ |", "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for _, r in bc.iterrows():
        lines.append(f"| {r.group} | `{r.combo}` | {r.base_psnr:.2f}→{r.rest_psnr:.2f} | {r.psnr_gain:+.2f} | {r.rest_ssim:.4f} | {r.rest_lpips:.3f} | {r.rest_niqe:.2f} | {r.rest_maniqa:.3f} | {r.rest_musiq:.1f} |")
    out_md = os.path.join(args.results_dir, f"{args.tag.upper()}_REPORT.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[REPORT] Saved {out_md}", flush=True)


if __name__ == "__main__":
    main()
