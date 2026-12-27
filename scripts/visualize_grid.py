"""
Visual Before/After Comparison Grid for MAIR++
==============================================
Generates high-resolution side-by-side comparison grids:
  - MiO100 mode (default): Input (Degraded) | MAIR++ Output | Ground Truth
  - Custom folder mode:    Before (Input)   | After (Output) [+ GT if --gt-dir]
  - Single image mode:     Before (Input)   | After (Output) [+ GT if --gt]

All outputs and caches are kept strictly inside F:\\Mair.

Examples:
  # 6 representative MiO100 combos (Groups A, B, C) using Router v2:
  python scripts/visualize_grid.py

  # Specific combos or more samples:
  python scripts/visualize_grid.py --combos "rain+haze" "haze+noise" "dark+noise" "defocus blur+low resolution" --per-combo 1

  # Custom folder (e.g. real DeSmoke-LAP images, no GT):
  python scripts/visualize_grid.py --input-dir "datasets/DeSmoke-LAP dataset/smoke" --num 6 --out results/visual_grids/desmoke_grid.png

  # Single image:
  python scripts/visualize_grid.py --image "datasets/MiO100/Group B/haze+noise/001.png" --gt "datasets/MiO100/001.png"
"""

import argparse
import io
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
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.quality_evaluator import _compute_ssim_psnr as compute_ssim_psnr
from scheduler.scheduler import run_three_stage_scheduler

DEFAULT_COMBOS = [
    ("A", "rain+haze"),
    ("A", "dark+noise"),
    ("B", "haze+noise"),
    ("B", "rain+dark"),
    ("C", "dark+defocus blur+jpeg compression artifact"),
    ("C", "haze+motion blur+low resolution"),
]

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _silent(fn, *args, **kwargs):
    buf = io.StringIO()
    with redirect_stdout(buf):
        return fn(*args, **kwargs)


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _find_combo_dir(mio_dir: Path, combo_name: str):
    for g in ("A", "B", "C"):
        p = mio_dir / f"Group {g}" / combo_name
        if p.is_dir():
            return g, p
    return None, None


def _collect_samples(args):
    """Returns list of dicts: {label, deg_path, gt_path}."""
    samples = []
    if args.image:
        dp = Path(args.image)
        gp = Path(args.gt) if args.gt else None
        samples.append({"label": dp.name, "deg_path": dp, "gt_path": gp})
        return samples

    if args.input_dir:
        in_dir = Path(args.input_dir)
        gt_dir = Path(args.gt_dir) if args.gt_dir else None
        files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        files = files[: args.num]
        for dp in files:
            gp = (gt_dir / dp.name) if gt_dir else None
            if gp is not None and not gp.exists():
                gp = None
            samples.append({"label": dp.name, "deg_path": dp, "gt_path": gp})
        return samples

    mio_dir = Path(args.mio_dir)
    if args.combos:
        pairs = []
        for c in args.combos:
            g, p = _find_combo_dir(mio_dir, c)
            if p is not None:
                pairs.append((g, c, p))
            else:
                print(f"[WARN] Combo not found in MiO100: {c}")
    else:
        pairs = []
        for g, c in DEFAULT_COMBOS:
            p = mio_dir / f"Group {g}" / c
            if p.is_dir():
                pairs.append((g, c, p))

    for g, c, c_dir in pairs:
        files = sorted(c_dir.glob("*.png"))
        picked = files[args.offset : args.offset + args.per_combo]
        for dp in picked:
            gp = mio_dir / dp.name
            samples.append({
                "label": f"[G{g}] {c}\n{dp.name}",
                "deg_path": dp,
                "gt_path": gp if gp.exists() else None,
            })
    return samples


def _run_and_render(samples, args):
    has_gt = any(s["gt_path"] is not None for s in samples)
    ncols = 3 if has_gt else 2
    nrows = len(samples)

    sk = {
        "profile": args.profile,
        "gate_mode": "nriqa",
        "use_memory": False,
        "use_quality_gate": True,
        "use_redetection": False if args.use_router else True,
        "use_learned_router": args.use_router,
        "router_threshold": args.router_threshold,
    }

    fig_w = 5.0 * ncols
    fig_h = 3.8 * nrows + 0.9
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)
    fig.patch.set_facecolor("white")

    col_titles = (
        ["Input (Degraded)", f"Output (MAIR++ {args.profile.title()})", "Ground Truth (Clean)"]
        if has_gt
        else ["Before (Input)", f"After (MAIR++ {args.profile.title()})"]
    )
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=13, fontweight="bold", pad=12)

    for i, s in enumerate(samples):
        dp = s["deg_path"]
        gp = s["gt_path"]
        deg = cv2.imread(str(dp))
        if deg is None:
            print(f"[SKIP] Cannot read {dp}")
            continue

        gt = cv2.imread(str(gp)) if gp is not None else None
        ref_shape = gt.shape if gt is not None else deg.shape
        deg_eval = deg if deg.shape == ref_shape else cv2.resize(deg, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_CUBIC)

        t0 = time.time()
        res = _silent(run_three_stage_scheduler, str(dp), verbose=False, **sk)
        dt = time.time() - t0

        rest_path = res.get("output_path")
        rest = deg_eval
        if rest_path and os.path.exists(rest_path):
            loaded = cv2.imread(rest_path)
            if loaded is not None:
                rest = loaded if loaded.shape == ref_shape else cv2.resize(loaded, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_CUBIC)

        experts = " → ".join(res.get("experts_used", [])) or "none (unchanged)"
        rb = int(res.get("rollback_count", 0))

        # Clean up temp output written by scheduler
        if rest_path and os.path.abspath(rest_path) != os.path.abspath(str(dp)) and os.path.exists(rest_path):
            if args.keep_outputs:
                pass
            else:
                try:
                    os.remove(rest_path)
                except OSError:
                    pass

        axes[i, 0].imshow(_bgr_to_rgb(deg_eval))
        axes[i, 1].imshow(_bgr_to_rgb(rest))

        if gt is not None:
            base_ssim, base_psnr = compute_ssim_psnr(gt, deg_eval)
            rest_ssim, rest_psnr = compute_ssim_psnr(gt, rest)
            gain = rest_psnr - base_psnr
            axes[i, 0].set_xlabel(f"PSNR: {base_psnr:.2f} dB | SSIM: {base_ssim:.3f}", fontsize=9.5, labelpad=4)
            axes[i, 1].set_xlabel(
                f"PSNR: {rest_psnr:.2f} dB ({gain:+.2f}) | SSIM: {rest_ssim:.3f} | {dt:.1f}s | rb={rb}\n[{experts}]",
                fontsize=9.0,
                color="#0b6623" if gain >= 0 else "#b22222",
                labelpad=4,
            )
            if ncols == 3:
                axes[i, 2].imshow(_bgr_to_rgb(gt))
                axes[i, 2].set_xlabel(f"Reference ({gt.shape[1]}×{gt.shape[0]})", fontsize=9.5, labelpad=4)
            print(f"[{i+1}/{nrows}] {s['label'].replace(chr(10), ' ')} | {base_psnr:.2f}->{rest_psnr:.2f} ({gain:+.2f} dB) | SSIM {rest_ssim:.4f} | {dt:.1f}s | {experts}", flush=True)
        else:
            axes[i, 0].set_xlabel(f"{deg.shape[1]}×{deg.shape[0]}", fontsize=9.5, labelpad=4)
            axes[i, 1].set_xlabel(f"{dt:.1f}s | rb={rb} | [{experts}]", fontsize=9.0, labelpad=4)
            if ncols == 3:
                axes[i, 2].axis("off")
            print(f"[{i+1}/{nrows}] {s['label']} | {dt:.1f}s | {experts}", flush=True)

        axes[i, 0].set_ylabel(s["label"], fontsize=9.5, fontweight="bold", labelpad=8)
        for col in range(ncols):
            axes[i, col].set_xticks([])
            axes[i, col].set_yticks([])
            for spine in axes[i, col].spines.values():
                spine.set_edgecolor("#cccccc")
                spine.set_linewidth(0.8)

    router_tag = f"Learned Router (thr={args.router_threshold})" if args.use_router else "Heuristic Detector"
    fig.suptitle(f"MAIR++ Visual Comparison — {args.profile.title()} | {router_tag}", fontsize=15, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[SAVED] {out_path}", flush=True)

    if args.show:
        os.startfile(str(out_path))


def main():
    parser = argparse.ArgumentParser(description="Generate Before/After visual comparison grids for MAIR++")
    parser.add_argument("--mio-dir", default=os.path.join(ROOT, "datasets", "MiO100"))
    parser.add_argument("--combos", nargs="*", default=None, help="Specific MiO100 combo folder names")
    parser.add_argument("--per-combo", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0, help="Start index within each combo folder")
    parser.add_argument("--input-dir", default=None, help="Custom folder of input images")
    parser.add_argument("--gt-dir", default=None, help="Optional ground-truth folder matching --input-dir filenames")
    parser.add_argument("--num", type=int, default=6, help="Max images for --input-dir mode")
    parser.add_argument("--image", default=None, help="Single input image path")
    parser.add_argument("--gt", default=None, help="Optional GT image path for --image mode")
    parser.add_argument("--profile", choices=["full", "edge"], default="full")
    parser.add_argument("--no-router", dest="use_router", action="store_false", help="Use heuristic detector instead of learned router")
    parser.set_defaults(use_router=True)
    parser.add_argument("--router-threshold", type=float, default=0.45)
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "visual_grids", "mio100_before_after_grid.png"))
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--keep-outputs", action="store_true")
    parser.add_argument("--show", action="store_true", help="Open the saved grid image in the default viewer")
    args = parser.parse_args()

    samples = _collect_samples(args)
    if not samples:
        print("[ERROR] No matching images found.")
        sys.exit(1)
    _run_and_render(samples, args)


if __name__ == "__main__":
    main()
