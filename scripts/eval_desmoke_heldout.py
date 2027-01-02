"""
Strict Held-Out Dual-Dataset Surgical Smoke Evaluation (C18 vs All Baselines)
=============================================================================
Evaluates ALL methods strictly on UNSEEN test splits (zero data leakage):
  1. Augumented Data set TEST split : indices 22500..24999 (unpaired, n=50)
  2. DeSmoke-LAP UNSEEN surgeries   : TLH_16 & TLH_17 (unpaired, n=50; 25/case)

Metrics: NIQE↓, BRISQUE↓, MANIQA↑, MUSIQ↑, CLIP-IQA↑, J_dark↓, luma μ_Y,
         contrast σ_Y, saturation S, Laplacian variance, runtime (s/img),
         plus paired Wilcoxon signed-rank tests vs Hazy Input.
"""

import os
import sys
import time
import json
from pathlib import Path

ROOT = Path(r"F:\Mair")
CACHE_ROOT = ROOT / "models"
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch_cache"))
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "hf_cache"))
os.environ.setdefault("PYIQA_CACHE_DIR", str(CACHE_ROOT / "pyiqa_cache"))
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from core.dark_channel_prior import (
    compute_dark_channel,
    estimate_atmospheric_light,
    estimate_transmission,
    refine_transmission,
    recover_scene_radiance,
)
from experts.adaptive_fdiff_expert import _adaptive_fdiff_image, fuse_fdiff_dcp
from experts.clinical_desmoke_expert import clinical_desmoke_v2
from experts.lap_desmoke_gan_expert import run_desmoke_gan
from experts._sota_aio_runner import run_moce_ir_cdd11
from evaluation.no_ref_metrics import get_metric_suite

AUG_ROOT = Path(r"F:\Augumented Data set\Augumented Data set")
DSL_ROOT = ROOT / "datasets" / "DeSmoke-LAP dataset" / "Dataset"
AUG_CKPT = ROOT / "models" / "desmoke_gan" / "aug_desmoke_gan.pth"
DSL_CKPT = ROOT / "models" / "desmoke_gan" / "desmokelap_gan.pth"
OUT_RES = ROOT / "results"
OUT_GRID = OUT_RES / "visual_grids"
OUT_GRID.mkdir(parents=True, exist_ok=True)


def dcp_only(img_bgr):
    dc = compute_dark_channel(img_bgr, patch_size=15)
    atm = estimate_atmospheric_light(img_bgr, dc)
    t = estimate_transmission(img_bgr, atm, patch_size=15, omega=0.95)
    t = refine_transmission(img_bgr, t)
    return recover_scene_radiance(img_bgr, atm, t, t_min=0.1)


def compute_all_metrics(suite, img_bgr):
    gray_u8 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float32)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    dc = compute_dark_channel(img_bgr, patch_size=15)
    return {
        "niqe": float(suite.score_one("niqe", img_bgr)),
        "brisque": float(suite.score_one("brisque", img_bgr)),
        "maniqa": float(suite.score_one("maniqa", img_bgr)),
        "musiq": float(suite.score_one("musiq", img_bgr)),
        "clipiqa": float(suite.score_one("clipiqa", img_bgr)),
        "haze_dcp": float(dc.mean()),
        "luma_mean": float(gray.mean()),
        "luma_std": float(gray.std()),
        "sat_mean": float(hsv[:, :, 1].mean()),
        "lap_var": float(cv2.Laplacian(gray_u8, cv2.CV_64F).var()),
    }


def eval_split(suite, split_name, hazy_paths, clear_paths, vis_out_path, is_dsl=False):
    print(f"\n=== EVALUATING HELD-OUT SPLIT: {split_name} (n={len(hazy_paths)}) ===", flush=True)
    t_s = time.time()
    rows = []
    vis_idx = {0, len(hazy_paths) // 5, 2 * len(hazy_paths) // 5, 3 * len(hazy_paths) // 5, 4 * len(hazy_paths) // 5, len(hazy_paths) - 1}
    vis_data = []

    use_aug = AUG_CKPT.exists()
    use_dsl = DSL_CKPT.exists()

    for k, (hp, cp) in enumerate(zip(hazy_paths, clear_paths)):
        hazy = cv2.imread(str(hp))
        clear = cv2.imread(str(cp))
        if hazy is None or clear is None:
            continue
        # Normalize DeSmoke-LAP evaluation resolution cleanly to 256x256 for consistent metrics & fair speed
        if hazy.shape[0] != 256 or hazy.shape[1] != 256:
            hazy_eval = cv2.resize(hazy, (256, 256), interpolation=cv2.INTER_AREA)
        else:
            hazy_eval = hazy
        if clear.shape[0] != 256 or clear.shape[1] != 256:
            clear_eval = cv2.resize(clear, (256, 256), interpolation=cv2.INTER_AREA)
        else:
            clear_eval = clear

        methods = [("Hazy Input", hazy_eval, 0.0)]
        t0 = time.time(); out_dcp = dcp_only(hazy_eval); methods.append(("DCP Only (C1)", out_dcp, time.time() - t0))
        t0 = time.time(); out_fd = _adaptive_fdiff_image(hazy_eval); methods.append(("Adaptive FDiff", out_fd, time.time() - t0))
        t0 = time.time(); out_fus = fuse_fdiff_dcp(hazy_eval); methods.append(("FDiff+DCP (C14)", out_fus, time.time() - t0))
        t0 = time.time(); out_v2 = clinical_desmoke_v2(hazy_eval); methods.append(("Clinical FDiff+DCP v2", out_v2, time.time() - t0))
        t0 = time.time(); out_mc = run_moce_ir_cdd11(hazy_eval, tile=256); methods.append(("MoCE-IR CDD11", out_mc, time.time() - t0))
        out_aug = out_dsl = None
        if use_aug:
            t0 = time.time(); out_aug = run_desmoke_gan(hazy_eval, str(AUG_CKPT)); methods.append(("DCP-CycleGAN (Aug)", out_aug, time.time() - t0))
        if use_dsl:
            t0 = time.time(); out_dsl = run_desmoke_gan(hazy_eval, str(DSL_CKPT)); methods.append(("DCP-CycleGAN (DSL-FT)", out_dsl, time.time() - t0))
        methods.append(("Clear Reference*", clear_eval, 0.0))

        for mname, im, rt in methods:
            sc = compute_all_metrics(suite, im)
            sc.update({"split": split_name, "file": hp.name, "method": mname, "time_s": float(rt)})
            rows.append(sc)

        if k in vis_idx:
            vis_data.append((hp.name, hazy_eval, out_dcp, out_fus, out_v2, out_mc, out_aug, out_dsl, clear_eval))

        if (k + 1) % 10 == 0 or (k + 1) == len(hazy_paths):
            print(f"  {split_name}: {k+1}/{len(hazy_paths)} ({time.time()-t_s:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    cols = ["niqe", "brisque", "maniqa", "musiq", "clipiqa", "haze_dcp", "luma_mean", "luma_std", "sat_mean", "lap_var", "time_s"]
    order = ["Hazy Input", "DCP Only (C1)", "Adaptive FDiff", "FDiff+DCP (C14)", "Clinical FDiff+DCP v2",
             "MoCE-IR CDD11", "DCP-CycleGAN (Aug)", "DCP-CycleGAN (DSL-FT)", "Clear Reference*"]
    summ = df.groupby("method")[cols].mean()
    summ = summ.reindex([m for m in order if m in summ.index])
    print(f"\n--- SUMMARY: {split_name} ---", flush=True)
    print(summ.round(3).to_string(), flush=True)

    # Wilcoxon vs Hazy
    piv_h = df[df["method"] == "Hazy Input"].set_index("file")
    w_rows = []
    for m in order[1:-1]:
        if m not in summ.index:
            continue
        sub = df[df["method"] == m].set_index("file")
        common = sub.index.intersection(piv_h.index)
        wr = {"split": split_name, "method": m, "n": len(common)}
        for col in ("niqe", "brisque", "maniqa", "musiq", "clipiqa", "haze_dcp"):
            a, b = piv_h.loc[common, col].values, sub.loc[common, col].values
            if np.any(a != b):
                _, p = stats.wilcoxon(a, b)
                wr[f"{col}_delta"] = float(np.mean(b - a))
                wr[f"{col}_p"] = float(p)
        w_rows.append(wr)

    # Visual comparison grid
    panels_meta = [
        ("Hazy Input", 1), ("DCP Only", 2), ("FDiff+DCP (C14)", 3),
        ("Clinical v2 (0-tr)", 4), ("MoCE-IR (CVPR'25)", 5),
        ("DCP-GAN (Aug)", 6), ("DCP-GAN (DSL-FT)", 7), ("Clear Ref*", 8),
    ]
    fig, axes = plt.subplots(len(vis_data), len(panels_meta), figsize=(18.5, 13.8), facecolor="white")
    plt.subplots_adjust(hspace=0.26, wspace=0.05, top=0.92, bottom=0.02)
    for r_i, tup in enumerate(vis_data):
        nm = tup[0]
        for c_i, (lbl, ti) in enumerate(panels_meta):
            im = tup[ti] if tup[ti] is not None else tup[1]
            ax = axes[r_i, c_i]
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_xticks([]); ax.set_yticks([])
            highlight = c_i in (3, 5, 6)
            for sp in ax.spines.values():
                sp.set_edgecolor("#008080" if highlight else ("#C0392B" if c_i == 0 else "#CCCCCC"))
                sp.set_linewidth(2.2 if c_i in (5, 6) else (1.5 if c_i == 3 else 0.7))
            if r_i == 0:
                ax.set_title(lbl, fontsize=9.0, fontweight="bold",
                             color="#006666" if highlight else "#1B365D", pad=6)
            if c_i == 0:
                ax.set_ylabel(nm[:18], fontsize=8.0, fontweight="bold", color="#1B365D")
            niq = float(suite.score_one("niqe", im))
            br = float(suite.score_one("brisque", im))
            mu = float(suite.score_one("musiq", im))
            ax.set_xlabel(f"N:{niq:.2f} B:{br:.1f} M:{mu:.0f}", fontsize=6.5,
                          color="#006666" if highlight else "#333333")

    fig.suptitle(f"Held-Out Unpaired Surgical Smoke Test: {split_name}",
                 fontsize=13.5, fontweight="bold", color="#1B365D", y=0.968)
    fig.text(0.5, 0.946, "*Zero data leakage — all learned models evaluated strictly on unseen test indices / unseen surgeries (TLH_16, TLH_17)",
             ha="center", fontsize=8.8, color="#8B0000", style="italic")
    fig.savefig(vis_out_path, dpi=150, bbox_inches="tight", pad_inches=0.10, pil_kwargs={"quality": 92})
    plt.close(fig)
    print(f"Saved grid: {vis_out_path} ({vis_out_path.stat().st_size/1024:.0f} KB)", flush=True)
    return df, summ, w_rows


def main():
    suite = get_metric_suite()

    # 1. Augumented Data set STRICT HELD-OUT TEST SPLIT (indices 22500..24999)
    aug_idxs = np.linspace(22500, 24999, 50, dtype=int)
    aug_h = [AUG_ROOT / "Aug_hazy_images" / f"{i}_img.png" for i in aug_idxs]
    aug_c = [AUG_ROOT / "Aug_clear_images" / f"{i}_img.png" for i in aug_idxs]

    # 2. DeSmoke-LAP STRICT UNSEEN SURGERIES (TLH_16 & TLH_17, 25 per surgery = 50)
    dsl_h, dsl_c = [], []
    for case in ("TLH_16", "TLH_17"):
        hf = sorted((DSL_ROOT / case / "hazy").glob("*.png"))
        cf = sorted((DSL_ROOT / case / "clear").glob("*.png"))
        hi = np.linspace(0, len(hf) - 1, 25, dtype=int)
        ci = np.linspace(0, len(cf) - 1, 25, dtype=int)
        dsl_h.extend([hf[i] for i in hi])
        dsl_c.extend([cf[i] for i in ci])

    df_aug, s_aug, w_aug = eval_split(
        suite, "Augumented_TEST (22500-24999)", aug_h, aug_c,
        OUT_GRID / "heldout_aug_comparison.jpg", is_dsl=False
    )
    df_dsl, s_dsl, w_dsl = eval_split(
        suite, "DeSmoke-LAP_UNSEEN (TLH_16,TLH_17)", dsl_h, dsl_c,
        OUT_GRID / "heldout_desmokelap_comparison.jpg", is_dsl=True
    )

    pd.concat([df_aug, df_dsl], ignore_index=True).to_csv(OUT_RES / "desmoke_c18_heldout_per_image.csv", index=False)
    s_aug.to_csv(OUT_RES / "desmoke_c18_aug_test_summary.csv")
    s_dsl.to_csv(OUT_RES / "desmoke_c18_dsl_test_summary.csv")
    with open(OUT_RES / "desmoke_c18_wilcoxon.json", "w") as f:
        json.dump(w_aug + w_dsl, f, indent=2)
    print("\nALL HELD-OUT EVALUATIONS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
