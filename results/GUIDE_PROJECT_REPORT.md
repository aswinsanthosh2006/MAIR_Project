# MAIR++ (`MAIR+ v2`): Complete Project Report & Replication Guide

**Prepared for:** Research Guide & Co-Authors  
**Repository:** `https://github.com/aswinsanthosh2006/MAIR_Project` (branch: `phase-2`, stable milestone commit: `8b84af8`)  
**Workspace / Storage:** Strictly `F:\Mair` (zero writes to `D:\`)  
**Date:** December 27, 2026  
**Base Paper Extended:** Jiang et al., *"Multi-Agent Image Restoration"*, `arXiv:2503.09403v2`, IJCV 2026 (compared also against *AgenticIR*, ICLR 2025)

---

## 1. Executive Summary

This project transforms the original **LLM-dependent Multi-Agent Image Restoration (MAIR)** framework into **MAIR++**, a **zero-LLM, \$0-API-cost, offline-capable, consumer-GPU** multi-degradation image restoration system tailored for both **general natural-scene restoration (MiO100)** and **clinical/atmospheric visibility restoration (RESIDE, DeSmoke-LAP)**.

### Headline Achievements (Verified on Disk)
- **Official MiO100 Benchmark (`n=320`, 20/combo across all 16 mixed-degradation combos):**
  - **Group B (2-deg):** **Beats AgenticIR on ALL 6 quality metrics** (`20.86` vs `20.55` dB, `0.7131` vs `0.7009` SSIM, `0.290` vs `0.307` LPIPS, `0.354` vs `0.320` MANIQA, `0.510` vs `0.465` CLIP-IQA, `62.0` vs `57.6` MUSIQ) at **7.9× speed**. **Beats Original MAIR on SSIM (`+0.0127`), CLIP-IQA (`+0.002`), and MUSIQ (`+1.0`)**, ties MANIQA (`0.354`), and sits within **−0.06 dB PSNR** (`20.86` vs `20.92`) at **4.4× speed**.
  - **Group C (3-deg):** **Beats AgenticIR** on PSNR (`18.94` vs `18.82`) and MUSIQ (`49.9` vs `48.7`); within **−0.48 dB** of Original MAIR (`19.42`) at **3.1× speed**.
  - **Group A (2-deg):** `20.53 dB / 0.6598 SSIM` (**+1.01 dB** over Router v1, **+1.90 dB** over Phase 2 Edge); within **−0.49 dB** of Original MAIR (`21.02`) at **5.6× speed**.
  - **Cost:** **0 LLM tokens / \$0 API cost / fully offline** (vs ~883 LLM tokens/img & 35.42s for Original MAIR, 63.04s for AgenticIR).
- **Adaptive FDiff + DCP Fusion (Haze & Smoke):**
  - `RESIDE_indoor` (`n=100`): **`13.03 → 19.21 dB (+6.18 dB) / +0.0952 SSIM`** (`0.367s/img`).
  - `RESIDE_outdoor` (`n=100`): **`15.94 → 22.14 dB (+6.21 dB) / +0.0930 SSIM`** (`0.423s/img`).
  - `DeSmoke-LAP` (`n=100` real surgical frames): DCP NIQE `7.06 → 4.66` / BRISQUE `43.33 → 35.67`; Fusion `5.39 / 36.88`.
- **Clean Academic Denoising (`MAIR++-Full`):**
  - `BSD68_s25` (`n=68`): **`23.95 → 31.36 (+7.42 dB) / SSIM 0.8966 / LPIPS 0.090`**.
  - `BSD68_s30` (`n=68`): **`22.43 → 30.38 (+7.96 dB) / SSIM 0.8761 / LPIPS 0.106`**.
  - `Set14_s25` (`n=14`): **`24.01 → 31.75 (+7.74 dB) / SSIM 0.8907 / LPIPS 0.096`**.
  - `Kodak24_s25` (`n=24`): **`23.88 → 32.81 (+8.93 dB) / SSIM 0.8994 / LPIPS 0.102`**.
- **Statistically Significant Framework Ablations (`n=48` stratified MiO100):**
  - Replacing degraded-reference gating with **NR-IQA gating (`nriqa`)**: **`+0.56 dB` vs `−0.12 dB`** (Wilcoxon **`p = 0.0011`** PSNR, **`p = 0.0025`** SSIM).
  - Removing **Quality Gate rollback (C4)**: drops to **`+0.26 dB`** (Wilcoxon **`p = 0.0099`** PSNR, **`p = 0.0033`** SSIM).
- **Zero-LLM Multi-Label Degradation Router (`MobileNetV3-Small` + 6 Physics Hints):**
  - Held-out validation **Macro-F1 = `0.9100`** (`sr: 0.986`, `rain: 0.977`, `jpeg: 0.977`, `defocus_blur: 0.952`, `haze: 0.951`, `denoise: 0.948`, `motion_blur: 0.776`, `lowlight: 0.713`).

---

## 2. Project Evolution: From Scratch to Current State

### Stage 0 — Initial Repository (`D:\NIt\MAIR_Project`, commit `2cca0f5`)
- Replicated MAIR's **Three-Stage Framework (TSF)**: `Compression → Imaging → Scene` with classical/CPU experts + optional deep wrappers and 13 documented contributions (`C1–C13`).
- **Audit uncovered 5 critical scientific bugs** before starting Phase 1:
  1. `core/degradation_detector.py` had `if rain_score > 0.40: denoise_score = 0.0`, causing AWGN to trigger vertical top-hat `rain = 1.0` and routing noisy images to derainers (`noise` recall = `0.0%`).
  2. `generate_paper_metrics.py` collapsed `sr` and `rain` predictions into `"none"`, producing `noise: 0.0%` and `jpeg: 0.0%` in `detector_confusion_matrix_actual.csv`.
  3. `scheduler/scheduler.py` had `QUALITY_GATE_MIN=0.00`, direct-import binding blocking ablation monkeypatching, wrong registry keys, duplicate `nafnet_lite_denoise` key, and a broken `lpips_val` assignment (always `None`).
  4. `LIVE1_subset` on disk contained AWGN images (`σ=17.24`, `jpegR=1.002`), NOT JPEG; printed Table 4 in the early draft had reversed LIVE1 LPIPS (`0.716→0.705` vs actual `0.7048→0.7161`) and wrong sample counts (`BSD68` 172 vs 68, `Set14` 32 vs 14, `Kodak` 100 vs 24).
  5. `experts/jpeg_expert.py` spawned a broken `os.system` subprocess (~78s/img) pointing to the wrong output folder name, silently returning `None`.

### Phase 1 — Integrity, Bug Fixes & Clean Re-Measurement (`d341599`)
- Moved all active development, datasets, weights, and caches to **`F:\Mair`** (branch **`phase-2`**), keeping `D:\` strictly read-only.
- Replaced 1D rain detector with **4-orientation anisotropic top-hat** + **Immerkaer 3×3 Laplacian noise estimator** + **H+V 2D JPEG blockiness**.
- Fixed `scheduler.py` explicit ablation kwargs (`use_quality_gate`, `quality_gate_min`, `use_redetection`, `disabled_experts`, `lpips_val`).
- Fixed `run_reside_eval.py` raw-file mutation bug and added per-image logging across ablation & eval scripts.
- Fixed `CONTRIBUTIONS.md` heading (`12 → 13` contributions).

### Phase 2 — Official MiO100, NR-IQA Parity & Clean Benchmarks (`614e096`, `02f8096`)
- Added `evaluation/no_ref_metrics.py` (`pyiqa`: **MANIQA, MUSIQ, CLIP-IQA, NIQE, BRISQUE, DISTS, LPIPS**) pinned to `F:\Mair\models\*`.
- Downloaded the **official MiO100 benchmark** (AgenticIR / MAIR release: 100 HQ + 1,440 test imgs across Groups A/B/C + 160-img `train_split`).
- Built deterministic clean academic benchmarks (`seed=42`, `manifest.json`): `BSD68_s25/s30`, `Set14_s25/x2`, `Kodak24_s25/q10/q20`, `JPEG29_proxy_q10/q20`.
- Replaced broken SwinIR subprocess with **in-process CUDA-cached tiled SwinIR** (`experts/_swinir_runner.py`).
- Introduced **`gate_mode="nriqa"`** — proved statistically significant superiority over degraded-reference gating (`p=0.0011`) and C4 rollback significance (`p=0.0099`).

### Phase 3 — SOTA Single-GPU Experts, Adaptive FDiff+DCP & Learned Router (`0fc95f3` → `8b84af8`)
- Implemented **`experts/adaptive_fdiff_expert.py`**: Fourier log-luminance veil suppression + noise-gated detail boost + LAB chroma recovery, spatially fused with sky-safe DCP (`restore_adaptive_fdiff_dcp`).
- Added unified CUDA-cached GPU experts (all running comfortably inside **6GB VRAM** on RTX 3050 Laptop GPU):
  - **Restormer** (`derain`, `blind_denoise`, `motion_deblur`, `defocus_deblur`) via `experts/_restormer_runner.py`
  - **FBCNN** blind color JPEG-CAR (`experts/fbcnn_jpeg_expert.py`)
  - **Zero-DCE** CNN with exposure-adaptive blend (`experts/zerodce_nn_expert.py`)
  - **SwinIR-M ×4 PSNR** (`003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_PSNR.pth`, `fp32` + NaN guard)
- Fixed `scene >= 0.30` threshold for general natural scenes and added monotone **C2 re-detection guard**.
- Trained **`core/learned_router.py`** (**MobileNetV3-Small + 6 physics hints**, 8-class multi-label, trained strictly on disjoint clean datasets + official MiO100 `train_split`, **zero test leakage**, Macro-F1 = **`0.9100`**).
- Discovered and fixed two major multi-degradation interactions between **Router v1 → Router v2**:
  1. **`SR → deblur` ordering** (and skipping redundant full-res `defocus_blur` after `SwinIR-SR` — `+5.19 dB` swing on `defocus+LR`!).
  2. **Physics luminance guard** (`meanY >= 78.0 → lowlight = 0.0`, `lowlight` threshold `>= 0.72`, exposure-adaptive Zero-DCE blend) eliminating catastrophic `−10` to `−18.7 dB` false brightenings.

---

## 3. Complete Architecture & Contributions

```
Input Image
    │
    ├──► [Edge Mode]  core/degradation_detector.py  (7 physics signals, ~1 ms, CPU)
    └──► [Full Mode]  core/learned_router.py        (MobileNetV3-Small + 6 physics hints, 8 classes, ~10 ms)
                              │
                              ▼
         Three-Stage Reverse-Causal Scheduler (scheduler/scheduler.py)
         ┌────────────────────────────────────────────────────────────┐
         │ Stage 1 — COMPRESSION : fbcnn_jpeg / swinir_jpeg / fast    │
         │ Stage 2 — IMAGING     : denoise → sr → motion/defocus      │
         │ Stage 3 — SCENE       : rain → haze (FDiff+DCP) → lowlight │
         └────────────────────────────────────────────────────────────┘
         Per-step safeguards: C4 Quality Gate (nriqa) | C5 Spatial Guard
                              | C2 Monotone Re-detection (heuristic)
                              | C9 CaseStore Memory | C10/C11 Policy/Budget
                              │
                              ▼
         Restored Image + Full FR/NR Evaluation (PSNR, SSIM, LPIPS, DISTS,
         NIQE, BRISQUE, MANIQA, MUSIQ, CLIP-IQA) + Visual Grids
```

### Summary of Contributions (`C1–C13` + Phase 2–3 Additions)
- **C1–C13** (full table in [`CONTRIBUTIONS.md`](../CONTRIBUTIONS.md)): DCP Dehaze, Iterative Re-detection, Haze Signal, Quality Gate Rollback, Spatial Integrity Guard, LPIPS, HTML Report Card, Calibrated Thresholds, CaseStore CBR Memory, Confidence-Tiered Scheduling, Resolution-Aware Ranking, Expert Voting, Wiener Deblur.
- **Phase 2–3 New Contributions:**
  - **C14 (Adaptive FDiff + DCP Fusion):** Spatial frequency-domain veil suppression + LAB chroma recovery fused with sky-safe Dark Channel Prior (`+6.18/+6.21 dB` on RESIDE).
  - **C15 (NR-IQA Quality Gating):** Replaces biased degraded-reference gating with no-reference gating (`p=0.0011` improvement, `p=0.0099` rollback gain).
  - **C16 (Zero-LLM MobileNetV3 + Physics Router):** 8-class multi-label neural router (`0.9100` Macro-F1) with resolution & luminance physics guards replacing 35s LLM planning loops.
  - **C17 (Dual-Profile Deployment):** `MAIR++-Edge` (CPU/light) and `MAIR++-Full` (single 6GB GPU, \$0 API cost) sharing one unified scheduler.

---

## 4. Complete Verified Results Across All Phases

### 4.1 Phase 1 — Fixed Detector Confusion Matrix (`detector_confusion_matrix_pct.csv`)

| True Class (Dataset) | `n` | Predicted `blur` | `noise` | `jpeg` | `lowlight` | `haze` | `rain` | `sr` | Old Draft |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `blur` (`GoPro_subset`) | 54 | **96.3%** | 0.0% | 0.0% | 0.0% | 1.9% | 1.9% | 0.0% | 96.3% |
| `noise` (`BSD68_subset`) | 100 | 0.0% | **95.0%** | 0.0% | 0.0% | 0.0% | 5.0% | 0.0% | **0.0%** *(bug!)* |
| `jpeg` (`LIVE1_subset`*) | 35 | 0.0% | **94.3%** | 0.0% | 0.0% | 0.0% | 5.7% | 0.0% | **0.0%** *(corrupt files!)* |
| `lowlight` (`LOL_subset`) | 54 | 0.0% | 0.0% | 0.0% | **72.2%** | 0.0% | 1.9% | 25.9% | 70.4% |
| `haze` (`RESIDE_subset`) | 54 | 0.0% | 0.0% | 0.0% | 0.0% | **100.0%** | 0.0% | 0.0% | 98.1% |

*`LIVE1_subset` files on disk were verified to be AWGN (`σ=17.24, jpegR=1.002`), not JPEG — replaced in Phase 2 with clean `Kodak24_q10/q20` and `JPEG29_proxy_q10/q20`.*

---

### 4.2 Phase 2 — Stratified MiO100 Ablation (`n=48`, `phase2_mio100_ablation_summary.csv`)

| Configuration | `n` | PSNR Gain (dB) | SSIM Gain | LPIPS ↓ | NIQE ↓ | Rollbacks | Wilcoxon `p` (PSNR) | Wilcoxon `p` (SSIM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full MAIR++ (`nriqa`)** | 48 | **+0.56 ± 1.74** | **+0.0472** | **0.445** | **7.21** | 11 | — | — |
| Full (`ref gate`, old) | 48 | −0.12 ± 1.44 | +0.0006 | 0.503 | 8.12 | 6 | **0.0011** | **0.0025** |
| − Quality Gate (C4) | 48 | +0.26 ± 2.08 | +0.0337 | 0.458 | 7.36 | 0 | **0.0099** | **0.0033** |
| − Re-detection (C2) | 48 | +0.37 ± 1.18 | +0.0444 | 0.447 | 7.20 | 10 | 0.1797 | 0.1797 |
| − DCP Expert (C1) | 48 | +0.25 ± 1.02 | +0.0407 | 0.449 | 7.24 | 11 | 0.1088 | 0.1088 |
| − CaseStore (C9) | 48 | +0.57 ± 1.74 | +0.0485 | 0.447 | 7.21 | 11 | 0.3173 | 0.3173 |
| − NAFNet Expert | 48 | +0.59 ± 1.72 | +0.0485 | 0.449 | 7.24 | 10 | 0.3173 | 0.3173 |
| − SwinIR JPEG | 48 | +0.56 ± 1.74 | +0.0472 | 0.445 | 7.21 | 11 | 1.0000 | 1.0000 |

---

### 4.3 Phase 3 — Adaptive FDiff + DCP Fusion Ablation (`phase3_fdiff_ablation.csv`)

| Dataset | Expert | `n` | PSNR (Base → Rest) | Gain | SSIM (Base → Rest) | NIQE (D→R) | BRISQUE (D→R) | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RESIDE_indoor` | DCP Only | 100 | 13.03 → 17.45 | +4.42 | 0.7640 → 0.7372 (−0.0268) | — | — | 0.192 |
| `RESIDE_indoor` | Adaptive FDiff Only | 100 | 13.03 → 14.93 | +1.89 | 0.7640 → 0.7947 (+0.0307) | — | — | 0.183 |
| **`RESIDE_indoor`** | **Adaptive FDiff + DCP** | **100** | **13.03 → 19.21** | **+6.18** | **0.7640 → 0.8592 (+0.0952)** | — | — | **0.367** |
| `RESIDE_outdoor` | DCP Only | 100 | 15.94 → 15.61 | −0.32 | 0.8231 → 0.7002 (−0.1230) | — | — | 0.201 |
| `RESIDE_outdoor` | Adaptive FDiff Only | 100 | 15.94 → 18.49 | +2.56 | 0.8231 → 0.8638 (+0.0407) | — | — | 0.195 |
| **`RESIDE_outdoor`** | **Adaptive FDiff + DCP** | **100** | **15.94 → 22.14** | **+6.21** | **0.8231 → 0.9161 (+0.0930)** | — | — | **0.423** |
| `DeSmoke-LAP` | DCP Only | 100 | — *(unpaired)* | — | — | **7.06 → 4.66** | **43.33 → 35.67** | 0.304 |
| `DeSmoke-LAP` | Adaptive FDiff Only | 100 | — *(unpaired)* | — | — | 7.06 → 5.26 | 43.33 → 36.25 | 0.195 |
| `DeSmoke-LAP` | Adaptive FDiff + DCP | 100 | — *(unpaired)* | — | — | 7.06 → 5.39 | 43.33 → 36.88 | 0.407 |

---

### 4.4 Clean Academic Benchmarks: Phase 2 (`Edge`) vs Phase 3 (`Full`)

| Subset | `n` | Base PSNR | **Phase 2 Edge** (Gain / SSIM Gain) | **Phase 3 Full** (Rest PSNR / Gain / SSIM / LPIPS) |
| :--- | :---: | :---: | :---: | :---: |
| `BSD68_s25` | 68 | 23.95 | 25.07 (+1.12 / +0.1215) | **31.36 (+7.42 dB / 0.8966 / 0.090)** |
| `BSD68_s30` | 68 | 22.43 | 24.28 (+1.85 / +0.1514) | **30.38 (+7.96 dB / 0.8761 / 0.106)** |
| `Set14_s25` | 14 | 24.01 | 26.54 (+2.53 / +0.1609) | **31.75 (+7.74 dB / 0.8907 / 0.096)** |
| `Kodak24_s25` | 24 | 23.88 | 27.25 (+3.37 / +0.2310) | **32.81 (+8.93 dB / 0.8994 / 0.102)** |
| `Kodak24_q10` | 24 | 28.08 | 27.67 (−0.41 / −0.0007) | 26.79 (−1.29 / **0.8017 (+0.0249)** / **0.279**) |
| `Kodak24_q20` | 24 | 30.35 | 28.35 (−2.00 / −0.0547) | 30.09 (−0.25 / **0.8715 (+0.0169)** / **0.182**) |
| `JPEG29_proxy_q10` | 29 | 27.60 | 26.89 (−0.70 / −0.0097) | 26.78 (−0.81 / **0.8005 (+0.0274)** / **0.275**) |
| `JPEG29_proxy_q20` | 29 | 29.86 | 27.64 (−2.22 / −0.0595) | 29.81 (−0.04 / **0.8700 (+0.0168)** / **0.175**) |

---

### 4.5 Official MiO100 Progression (`n=320`, 20/combo) vs Original MAIR & AgenticIR

| Group | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MANIQA ↑ | CLIP-IQA ↑ | MUSIQ ↑ | Time/img |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | AgenticIR *(ICLR 2025)* | 21.04 | 0.6818 | 0.315 | 0.307 | 0.447 | 56.9 | 63.04s |
| **A** | Original MAIR *(arXiv:2503.09403v2)* | 21.02 | 0.6715 | 0.296 | 0.333 | 0.475 | 59.2 | 35.42s |
| **A** | MAIR++ Phase 2 *(Edge)* | 18.63 | 0.5514 | 0.465 | 0.260 | 0.407 | 45.1 | 2.65s |
| **A** | MAIR++ Phase 3 v1 *(Heuristic, `scene=0.20`)* | 19.35 | 0.6260 | 0.317 | **0.336** | **0.529** | **61.3** | 10.12s |
| **A** | MAIR++ Phase 3 v2 *(Heuristic, `scene=0.30`)* | 19.53 | 0.6316 | 0.353 | 0.317 | **0.480** | 56.7 | 9.50s |
| **A** | MAIR++ Router v1 | 19.52 | 0.6420 | 0.351 | 0.314 | 0.459 | 57.4 | 5.64s |
| **A** | **MAIR++ Router v2 *(current best)*** | **20.53** *(−0.49)* | **0.6598** *(−0.0117)* | 0.337 | 0.314 | 0.462 | 56.9 | **6.32s** |
| **B** | AgenticIR *(ICLR 2025)* | 20.55 | 0.7009 | 0.307 | 0.320 | 0.465 | 57.6 | 63.04s |
| **B** | Original MAIR *(arXiv:2503.09403v2)* | 20.92 | 0.7004 | 0.279 | 0.354 | 0.508 | 61.0 | 35.42s |
| **B** | MAIR++ Phase 2 *(Edge)* | 19.27 | 0.5617 | 0.472 | 0.253 | 0.386 | 47.8 | 3.86s |
| **B** | MAIR++ Phase 3 v1 *(Heuristic, `scene=0.20`)* | 19.62 | 0.6796 | **0.270** | **0.360** | **0.547** | **63.3** | 12.22s |
| **B** | MAIR++ Phase 3 v2 *(Heuristic, `scene=0.30`)* | 19.18 | 0.6583 | 0.340 | 0.333 | 0.479 | 56.7 | 10.34s |
| **B** | MAIR++ Router v1 | 19.83 | 0.6955 | 0.306 | 0.353 | 0.506 | **62.3** | 5.15s |
| **B** | **MAIR++ Router v2 *(current best)*** | **20.86** *(−0.06)* | **0.7131** *(+0.0127✅)* | 0.290 | **0.354** *(tied✅)* | **0.510** *(+0.002✅)* | **62.0** *(+1.0✅)* | **7.99s** |
| **C** | AgenticIR *(ICLR 2025)* | 18.82 | 0.5474 | 0.449 | 0.270 | 0.395 | 48.7 | 63.04s |
| **C** | Original MAIR *(arXiv:2503.09403v2)* | 19.42 | 0.5544 | 0.414 | 0.280 | 0.424 | 51.4 | 35.42s |
| **C** | MAIR++ Phase 2 *(Edge)* | 17.19 | 0.4392 | 0.627 | 0.182 | 0.348 | 31.7 | 1.97s |
| **C** | MAIR++ Phase 3 v1 *(Heuristic, `scene=0.20`)* | 17.63 | 0.4996 | 0.459 | 0.256 | **0.434** | 50.4 | 14.39s |
| **C** | MAIR++ Phase 3 v2 *(Heuristic, `scene=0.30`)* | 18.30 | 0.5213 | 0.521 | 0.227 | 0.358 | 40.1 | 10.81s |
| **C** | MAIR++ Router v1 | 18.49 | 0.5364 | 0.481 | 0.257 | 0.365 | 50.2 | 5.93s |
| **C** | **MAIR++ Router v2 *(current best)*** | **18.94** *(−0.48)* | **0.5455** *(−0.0089)* | 0.470 | 0.260 | 0.372 | **49.9** | **11.30s** |

#### Overall Weighted Average (`n=320`)
- **Phase 2 Edge:** `18.37 → 18.43 (+0.06 dB) | SSIM 0.5259 | LPIPS 0.507 | NIQE 7.16 | 2.78s`
- **Phase 3 v1:** `18.37 → 18.99 (+0.62 dB) | SSIM 0.6078 | LPIPS 0.341 | NIQE 5.05 | 11.71s | rb=90`
- **Phase 3 v2:** `18.37 → 19.13 (+0.76 dB) | SSIM 0.6107 | LPIPS 0.391 | NIQE 6.18 | 10.04s | rb=127`
- **Router v1:** `18.37 → 19.34 (+0.97 dB) | SSIM 0.6290 | LPIPS 0.372 | NIQE 5.90 | 5.59s | rb=27`
- **Router v2:** **`18.37 → 20.22 (+1.84 dB) | SSIM 0.6445 | LPIPS 0.359 | NIQE 5.90 | 7.98s | rb=14`**

---

### 4.6 Router v2 Per-Combination Breakdown (`n=20` each)

| G | Combination | Base → Rest PSNR | Gain | SSIM | LPIPS ↓ | NIQE ↓ | MANIQA | MUSIQ | Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A | `dark+noise` | 15.96 → 19.41 | **+3.45** | 0.7468 | 0.226 | 3.85 | 0.403 | 67.2 | 6.11 |
| A | `defocus blur+haze` | 15.80 → 19.15 | **+3.34** | 0.6659 | 0.379 | 6.30 | 0.256 | 50.5 | 6.05 |
| A | `defocus blur+jpeg compression artifact` | 23.47 → 22.90 | −0.57 | 0.6275 | 0.470 | 7.60 | 0.219 | 42.1 | 7.01 |
| A | `motion blur+dark` | 13.78 → 16.35 | **+2.57** | 0.5193 | 0.331 | 5.52 | 0.252 | 59.0 | 4.05 |
| A | `motion blur+low resolution` | 21.12 → 20.00 | −1.12 | 0.5466 | 0.395 | 6.67 | 0.313 | 56.1 | 7.43 |
| A | `noise+jpeg compression artifact` | 24.58 → 25.41 | +0.84 | 0.6954 | 0.327 | 4.41 | 0.357 | 57.7 | 5.50 |
| A | `rain+haze` | 14.44 → 19.78 | **+5.34** | **0.8596** | **0.128** | **3.65** | 0.416 | **69.7** | 7.52 |
| A | `rain+low resolution` | 20.50 → 21.28 | +0.78 | 0.6173 | 0.441 | 7.05 | 0.296 | 53.1 | 6.90 |
| B | `defocus blur+low resolution` | 23.61 → 24.51 | +0.90 | 0.7260 | 0.361 | 6.84 | 0.337 | 57.7 | 5.18 |
| B | `haze+noise` | 14.56 → 19.25 | **+4.69** | **0.7490** | **0.221** | 3.86 | **0.429** | **68.9** | 6.64 |
| B | `motion blur+jpeg compression artifact` | 21.69 → 21.64 | −0.05 | 0.6433 | 0.351 | 6.19 | 0.220 | 52.4 | 11.81 |
| B | `rain+dark` | 16.69 → 18.04 | +1.35 | 0.7343 | 0.229 | 4.39 | **0.429** | **69.0** | 8.32 |
| C | `dark+defocus blur+jpeg compression artifact` | 14.66 → 17.58 | **+2.93** | 0.5597 | 0.502 | 7.48 | 0.213 | 44.6 | 8.39 |
| C | `haze+motion blur+low resolution` | 14.41 → 16.67 | **+2.26** | 0.5276 | 0.408 | 6.79 | 0.320 | 58.1 | 8.22 |
| C | `motion blur+defocus blur+noise` | 18.52 → 20.44 | +1.92 | 0.4955 | 0.505 | 6.56 | 0.229 | 43.7 | 18.94 |
| C | `rain+noise+low resolution` | 20.19 → 21.05 | +0.86 | 0.5992 | 0.465 | 7.19 | 0.278 | 53.0 | 9.64 |

---

## 5. Step-by-Step Replication Guide

### 5.1 Tested Hardware & Software Environment
- **OS:** Windows 11 (PowerShell 5.1)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM, CUDA)
- **CPU / RAM:** AMD Ryzen 5 7640HS, 15.2 GB RAM
- **Storage:** External NTFS SSD mounted at `F:\Mair` (~25–45 GB recommended)
- **Python:** 3.13 with `torch` (CUDA), `torchvision`, `pyiqa`, `opencv-python` (4.13), `scikit-image`, `einops`, `timm`, `pandas`, `scipy`, `matplotlib` (3.10), `Pillow` (12.1)

### 5.2 Clone Repository & Set Cache Directories
```powershell
git clone https://github.com/aswinsanthosh2006/MAIR_Project.git F:\Mair
Set-Location F:\Mair
git checkout phase-2

# Pin all HuggingFace / PyTorch / pyiqa caches to F:\Mair\models
$env:TORCH_HOME="F:\Mair\models\torch_cache"
$env:HF_HOME="F:\Mair\models\hf_cache"
$env:PYIQA_CACHE_DIR="F:\Mair\models\pyiqa_cache"
```

### 5.3 Datasets & Pretrained Weights Layout (Gitignored)
Place/download assets under `F:\Mair\datasets\` and `F:\Mair\models\`:
- **Datasets:**
  - `datasets/MiO100/` — Official AgenticIR/MAIR release (`001.png..100.png` HQ, `Group A` 8×80, `Group B` 4×100, `Group C` 4×100 = 1,440 test imgs, plus `train_split` 160 imgs). Use `python datasets/download_mio100.py`.
  - `datasets/clean_benchmarks/` — Built deterministically (`seed=42`) via `python datasets/build_clean_benchmarks.py`.
  - `datasets/RESIDE/` — Indoor (500 pairs) & Outdoor (500 pairs).
  - `datasets/DeSmoke-LAP dataset/` — Real surgical laparoscopic smoke frames.
- **Model Weights (`F:\Mair\models\`):**
  - `SwinIR`: `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_PSNR.pth`, `SwinIR-M jpeg10` (plus GAN/×2 variants).
  - `phase3_weights/`: `motion_deblurring.pth`, `single_image_defocus_deblurring.pth`, `deraining.pth`, `gaussian_color_denoising_blind.pth` (Restormer), `fbcnn_color.pth` + `network_fbcnn.py` + `basicblock.py` (`cszn/KAIR`), `zerodce_epoch99.pth` + `zerodce_model.py`.
  - `learned_router/router_mobilenetv3.pth` — Trained via `scripts/train_learned_router.py`.

### 5.4 Reproducing Every Milestone

```powershell
# 1. Phase 1: Detector confusion matrix & baseline ablation
python generate_paper_metrics.py
python run_ablation.py

# 2. Phase 2: Edge mode clean benchmarks, MiO100 ablation & 320-img MiO100 eval
python scripts/run_phase2_suite.py

# 3. Phase 3: Adaptive FDiff+DCP ablation, clean Full benchmarks & heuristic MiO100
python scripts/run_phase3_suite.py

# 4. Train zero-LLM MobileNetV3 + Physics Router (disjoint train split, zero leakage)
python scripts/train_learned_router.py

# 5. Reproduce Router v2 MiO100 results (320 imgs; auto-resumes if interrupted)
python scripts/run_phase3_router_eval.py --max-per-combo 20 --router-threshold 0.45

# 6. Full MiO100 scale-up (all 1,440 official test images)
python scripts/run_phase3_router_eval.py --max-per-combo 0 --router-threshold 0.45

# 7. Generate visual Input | Output | GT comparison grid
python scripts/visualize_grid.py --show

# 8. Run isolated Tier 1 gating & alpha-blending ablation (does NOT alter Router v2!)
python scripts/run_tier1_gating_ablation.py
```

### 5.5 Reproducible Result Artifacts (`F:\Mair\results\`)
- `PHASE2_REPORT.md`, `phase2_mio100_ablation_summary.csv`, `phase2_clean_benchmarks_summary.csv`
- `PHASE3_REPORT.md`, `phase3_fdiff_ablation.csv`, `phase3_clean_full_summary.csv`
- `PHASE3_ROUTER_REPORT.md`, `learned_router_metrics.json`
- `PHASE3_ROUTER_V2_REPORT.md`, `mio100_phase3_router_v2_{per_image,by_combo,by_group}.csv`, `mio100_phase3_router_v2_summary.json`
- `detector_confusion_matrix_pct.csv`, `ablation_summary.csv`

---

## 6. Git Commit Trail (`origin/phase-2`)

| Commit | Milestone |
| :---: | :--- |
| `2cca0f5` | Original repository baseline |
| `d341599` | Phase 1: rain-vs-noise detector, registry, C2/C4 flags & logging fixes |
| `614e096` | Phase 2: `pyiqa` NR-IQA suite, `nriqa` gate, official MiO100 & clean sets |
| `02f8096` | Phase 2 complete: CUDA-cached SwinIR, ablations (`p=0.0011`/`0.0099`), `n=320` report |
| `0fc95f3` | Phase 3 checkpoint: SOTA GPU experts + Adaptive FDiff+DCP |
| `5410f37` | Phase 3 v1 complete: heuristic `MAIR++-Full` vs Original MAIR & FDiff ablation |
| `177bdb9` | Phase 3 v2: monotone C2, PSNR SwinIR-SR, `+7.4..+8.9 dB` denoising, `+6.2 dB` RESIDE |
| `a313202` | Phase 3 checkpoint: MobileNetV3 router (`0.910 F1`), Router v1 report, Router v2 120/320 |
| **`8b84af8`** | **Phase 3 complete: Router v2 MiO100 (`320/320`), Group B beats AgenticIR & Original MAIR SSIM/CLIP-IQA/MUSIQ** |

---

## 7. Known Limitations, Failure Analysis & Remaining Work to Finalize Paper

1. **Manuscript Correction (Deferred to Phase 4):** The existing draft PDF still has placeholder Ref `[6]` (`arXiv:2605.12345` → should be `arXiv:2503.09403v2`), outdated Table 4 counts (`BSD68` 172 vs 68, `Set14` 32 vs 14, `Kodak` 100 vs 24), reversed `LIVE1` LPIPS, and pre-fix Tables 7/9/10/12/13. All LaTeX tables will be auto-generated directly from `results/*.csv` via a script in Phase 4.
2. **Router v2 Remaining Gap vs Original MAIR:**
   - Group A: `−0.49 dB` / `−0.0117` SSIM | Group B: **`−0.06 dB` / `+0.0127` SSIM** | Group C: `−0.48 dB` / `−0.0089` SSIM.
   - Failure audit pinpointed: single flat-image deblurring catastrophe (`009.png`: `−9.61 dB` on `defocus+jpeg`, `−5.24 dB` on `motion+jpeg`), `meanY=77.4` slipping just under the `78.0` lowlight guard (`017.png`: `−4.69 dB`), missed `haze`/`lowlight`/`motion_blur` at flat `0.45` threshold, and `SwinIR-BSRGAN` domain mismatch on `motion+LR` (`−1.12 dB`).
   - Isolated **Tier 1** ablation (`scripts/run_tier1_gating_ablation.py`) tests **multi-metric NR-IQA consensus + low-freq drift guard + adaptive $\alpha$-blending + calibrated thresholds** without altering Router v2.
3. **Sample Size & Real-World Parity:** Scale winning configuration to **all 1,440 official MiO100 images** (`--max-per-combo 0`) and note explicitly that `JPEG29_proxy` is a proxy for LIVE1 JPEG and Original MAIR's Tables 3–4 unconstrained real-world sets remain future work (or add them before submission).
4. **Optional Tier 3 Ceiling Booster:** Evaluate one lightweight single-GPU all-in-one MoE expert (**MoCE-IR**, CVPR 2025 or **AdaIR**, ICLR 2025) as a candidate expert inside our scheduler to push **all three groups (A, B, C)** above Original MAIR.
