<div align="center">

# MAIR++ (`MAIR+ v2`)
### Zero-LLM Multi-Agent Image Restoration with Learned Physics-Guided Routing

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%206GB-ee4c2c?style=for-the-badge&logo=pytorch)](https://pytorch.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.13-green?style=for-the-badge&logo=opencv)](https://opencv.org)
[![Branch](https://img.shields.io/badge/Branch-phase--2-teal?style=for-the-badge)](https://github.com/aswinsanthosh2006/MAIR_Project/tree/phase-2)
[![API Cost](https://img.shields.io/badge/LLM%20API%20Cost-%240-brightgreen?style=for-the-badge)]()
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

> **An offline, zero-API-cost, consumer-GPU extension of:**  
> Jiang et al., *"Multi-Agent Image Restoration"*, `arXiv:2503.09403v2` (*IJCV 2026*)  
> Benchmarked directly against **Original MAIR** and **AgenticIR** (*ICLR 2025*) on the official **MiO100** dataset, **RESIDE**, **DeSmoke-LAP**, and standard academic benchmarks.

</div>

---

## Key Highlights

- **Zero LLM / \$0 API Cost / 100% Offline:** Replaces ~35s cloud-LLM planning loops with a **MobileNetV3-Small + 6 physics-hint multi-label router** (`0.9100` Macro-F1, ~10 ms) and a deterministic **7-signal classical detector** (~1 ms) — privacy-safe for medical/surgical imagery (`DeSmoke-LAP`).
- **Consumer-GPU Ready:** Runs full deep restoration (`MAIR++-Full`) inside **6 GB VRAM** (RTX 3050 Laptop GPU) at **6.32–11.30s/img** (**3.1×–5.6× faster** than Original MAIR's `35.42s`, **7.9× faster** than AgenticIR's `63.04s` on Group B), plus CPU-only **`MAIR++-Edge`** (~2–3s/img).
- **Official MiO100 Wins (`n=320`, 16/16 positive combos, overall `+2.33 dB` / `20.70 dB`, `SSIM 0.6512`):**
  - **Weighted Overall (`n=320`):** **`MAIR++-Max v3` achieves `20.70 dB / 0.6512 SSIM`** — **OUTSCORES Original MAIR** (`20.59 dB / 0.6495 SSIM`, **`+0.11 dB / +0.0017 SSIM`**) and **AgenticIR** (`20.36 dB`, **`+0.34 dB`**) at **\$0 API cost** on a **6 GB laptop GPU**!
  - **Group A (2-deg):** **`21.02 dB / 0.6656 SSIM`** — **ties Original MAIR PSNR (`21.02 dB`)**!
  - **Group B (2-deg):** **`21.59 dB / 0.7229 SSIM / 0.514 CLIP-IQA`** — **beats Original MAIR by `+0.67 dB / +0.0225 SSIM / +0.006 CLIP-IQA`** and **beats AgenticIR by `+1.04 dB / +0.0220 SSIM`**!
  - **Group C (3-deg):** **`19.19 dB / 0.5505 SSIM`** — **beats AgenticIR by `+0.37 dB / +0.0031 SSIM / +0.7 MUSIQ`**; within `−0.23 dB` of Original MAIR (`19.42`).
  - **Standalone CVPR '25 / NeurIPS '25 All-in-One Baselines (`n=80`):** Outperforms **MoCE-IR** (`CDD11` & `AIO5`, CVPR 2025) and **BioIR5D** (NeurIPS 2025) by **`+1.01` to `+1.62 dB`** and **`+0.043` to `+0.046` SSIM** across **all three groups (A, B, C)**!
- **Adaptive FDiff + DCP Fusion (Haze & Smoke):** Delivers **`+6.18 dB / +0.0952 SSIM`** on `RESIDE_indoor` (`n=100`) and **`+6.21 dB / +0.0930 SSIM`** on `RESIDE_outdoor` (`n=100`) in ~0.4s/img.
- **State-of-the-Art Clean Denoising (`MAIR++-Full`):** **`+7.42 dB`** (`BSD68_s25`), **`+7.96 dB`** (`BSD68_s30`), **`+7.74 dB`** (`Set14_s25`), and **`+8.93 dB`** (`Kodak24_s25`).
- **Statistically Validated Quality Gating:** Switching from degraded-reference gating to **NR-IQA gating (`nriqa`)** improves MiO100 ablation gain from `−0.12 dB` to **`+0.56 dB`** (**Wilcoxon `p = 0.0011` PSNR, `p = 0.0025` SSIM**); removing Quality Gate rollback (C4) drops gain to `+0.26 dB` (**`p = 0.0099`**).

---

## Verified Progress: Initial Baseline (`main` @ `2cca0f5`) vs Current (`phase-2` @ `8b84af8`)

| Benchmark / Metric | Previous Baseline (`2cca0f5`) | Current `phase-2` (`8b84af8`) | Improvement |
| :--- | :---: | :---: | :---: |
| **`BSD68` Denoising (`σ=25`)** | `+3.05 dB / +0.1871 SSIM` *(mixed n=172)* | **`+7.42 dB / +0.3403 SSIM / LPIPS 0.090`** *(clean n=68)* | **+4.37 dB** |
| **`Set14` Denoising (`σ=25`)** | `+3.93 dB / +0.2314 SSIM` *(mixed n=32)* | **`+7.74 dB / +0.3239 SSIM / LPIPS 0.096`** *(clean n=14)* | **+3.81 dB** |
| **`Kodak24` Denoising (`σ=25`)** | `−0.85 dB / +0.0656 SSIM` *(mixed n=100)* | **`+8.93 dB / +0.4100 SSIM / LPIPS 0.102`** *(clean n=24)* | **+9.78 dB** |
| **`RESIDE_Indoor` Dehazing** | `+4.68 dB` *(DCP only)* | **`+6.18 dB / +0.0952 SSIM`** *(Adaptive FDiff+DCP)* | **+1.50 dB** |
| **`RESIDE_Outdoor` Dehazing** | `−0.71 dB` *(DCP only)* | **`+6.21 dB / +0.0930 SSIM`** *(Adaptive FDiff+DCP)* | **+6.92 dB** |
| **Noise Detector Recall** | `0.0%` *(rain-vs-noise bug)* | **`95.0%`** *(anisotropic 4-orient fix)* | **+95.0 pp** |
| **Official `MiO100` Benchmark** | Not evaluated | **`+1.84 dB` avg (`20.22 dB`), Group B beats AgenticIR all 6 metrics** | New parity |
| **Component Ablation Validity** | Broken (identical rows: `3.6209`) | **Significant (`nriqa` `p=0.0011`, C4 `p=0.0099`)** | Verified |
| **Deep Degradation Router** | None | **MobileNetV3-Small + 6 physics hints (`0.9100` Macro-F1)** | New C16 |
| **SwinIR Inference** | Broken subprocess (~78s/img) | **In-process CUDA-cached tiled runner** | Fixed + fast |

---

## Architecture

Real-world degradations occur in forward order (**Scene → Imaging → Compression**). MAIR++ restores them in **reverse-causal order**:

```
Degraded Input Image
    │
    ├──► [Edge Profile]  core/degradation_detector.py  (7 physics signals, ~1 ms, CPU)
    └──► [Full Profile]  core/learned_router.py        (MobileNetV3-Small + 6 physics hints, 8 classes, ~10 ms)
                              │
                              ▼
         Three-Stage Reverse-Causal Scheduler  (scheduler/scheduler.py)
         ┌────────────────────────────────────────────────────────────────┐
         │  STAGE 1 — COMPRESSION : fbcnn_jpeg / swinir_jpeg / fast_jpeg  │
         │  STAGE 2 — IMAGING     : denoise → sr → motion / defocus       │
         │  STAGE 3 — SCENE       : rain → haze (FDiff+DCP) → lowlight    │
         │                                                                │
         │  Safeguards: C4 NR-IQA Quality Gate + Rollback                 │
         │              C5 Spatial Integrity Guard                        │
         │              C2 Monotone Re-Detection (heuristic mode)         │
         │              C8–C12 Thresholds, Memory, Tiering, Budget, Vote  │
         └────────────────────────────────────────────────────────────────┘
                              │
                              ▼
         Restored Image + Full FR/NR Evaluation + HTML Report Card (C7)
         Metrics: PSNR, SSIM, LPIPS, DISTS, NIQE, BRISQUE, MANIQA, MUSIQ, CLIP-IQA
```

---

## Contributions (`C1–C17`)

### Core Framework & Classical Extensions (`C1–C13`)
| ID | Contribution | Module | Purpose |
| :--- | :--- | :--- | :--- |
| **C1** | DCP Dehazing Expert | `experts/dehaze_expert.py`, `core/dark_channel_prior.py` | Physics-based atmospheric haze removal (CPU, zero weights) |
| **C2** | Iterative Re-Detection | `core/iterative_context.py` | Re-runs detector post-stage with monotone guard |
| **C3** | DCP Haze Signal | `core/dark_channel_prior.py`, `core/degradation_detector.py` | Physics-based haze confidence score |
| **C4** | Quality Gate + Rollback | `core/quality_gate.py` | Rejects harmful stage outputs and restores prior state |
| **C5** | Spatial Integrity Guard | `core/spatial_integrity.py` | Validates output geometry and fixes mismatches |
| **C6** | LPIPS Perceptual Metric | `evaluation/quality_evaluator.py` | Perceptual similarity alongside PSNR/SSIM |
| **C7** | Per-Stage Report Card | `utils/report_generator.py` | Console + HTML explainability report with thumbnails |
| **C8** | Calibrated Thresholds | `config/thresholds.json`, `evaluation/calibrate_thresholds.py` | Config-driven stage activation boundaries |
| **C9** | Memory-Augmented Planning | `memory/case_store.py`, `memory/memory_planner.py` | Case-based reasoning bias from successful runs |
| **C10** | Confidence-Tiered Policy | `scheduler/confidence_policy.py` | High confidence → top-1; low → broader candidates |
| **C11** | Resolution-Aware Ranking | `core/tool_registry.py`, `scheduler/expert_selector.py` | Time-budget-aware expert prioritization |
| **C12** | Expert Voting Ensemble | `scheduler/voting_scheduler.py` | Evaluates top-2 candidates, keeps best |
| **C13** | Wiener Deconvolution Deblur | `experts/wiener_deblur_expert.py` | Frequency-domain blind deblur CPU fallback |

### Phase 2–3 Additions (`C14–C17`)
| ID | Contribution | Module | Key Result |
| :--- | :--- | :--- | :--- |
| **C14** | **Adaptive FDiff + DCP Fusion** | `experts/adaptive_fdiff_expert.py` | `+6.18 / +6.21 dB` on RESIDE Indoor/Outdoor (~0.4s/img) |
| **C15** | **NR-IQA Quality Gating** | `evaluation/no_ref_metrics.py`, `scheduler/scheduler.py` | Eliminates degraded-ref bias (`p=0.0011` vs ref, `p=0.0099` C4) |
| **C16** | **Zero-LLM Multi-Label Router** | `core/learned_router.py`, `scripts/train_learned_router.py` | `MobileNetV3-Small` + 6 physics hints (`0.9100` Macro-F1) |
| **C17** | **Dual-Profile Deployment** | `core/tool_registry.py`, `scheduler/scheduler.py` | Unified `MAIR++-Edge` (CPU) and `MAIR++-Full` (6 GB GPU) |

---

## Verified Benchmark Results

### 1. Official MiO100 (`n=320`, 20/combo across 16 combos) vs Published Baselines

| Group | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MANIQA ↑ | CLIP-IQA ↑ | MUSIQ ↑ | Time/img |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | AgenticIR *(ICLR 2025)* | 21.04 | 0.6818 | 0.315 | 0.307 | 0.447 | 56.9 | 63.04s |
| **A** | Original MAIR *(arXiv:2503.09403v2)* | 21.02 | 0.6715 | 0.296 | 0.333 | 0.475 | 59.2 | 35.42s |
| **A** | MAIR++ Phase 2 *(Edge)* | 18.63 | 0.5514 | 0.465 | 0.260 | 0.407 | 45.1 | 2.65s |
| **A** | MAIR++ Phase 3 v1 *(Heuristic, `scene=0.20`)* | 19.35 | 0.6260 | 0.317 | **0.336** | **0.529** | **61.3** | 10.12s |
| **A** | **MAIR++ Router v2 *(Full, ours)*** | **20.53** *(−0.49)* | **0.6598** *(−0.0117)* | 0.337 | 0.314 | 0.462 | 56.9 | **6.32s** |
| **A** | **MAIR++-Max v3 *(Full, ours, \$0)*** | **21.02** *(±0.00)* | **0.6656** *(−0.0059)* | 0.337 | 0.311 | 0.468 | 56.1 | ~16.5s |
| **B** | AgenticIR *(ICLR 2025)* | 20.55 | 0.7009 | 0.307 | 0.320 | 0.465 | 57.6 | 63.04s |
| **B** | Original MAIR *(arXiv:2503.09403v2)* | 20.92 | 0.7004 | 0.279 | 0.354 | 0.508 | 61.0 | 35.42s |
| **B** | MAIR++ Phase 2 *(Edge)* | 19.27 | 0.5617 | 0.472 | 0.253 | 0.386 | 47.8 | 3.86s |
| **B** | MAIR++ Phase 3 v1 *(Heuristic, `scene=0.20`)* | 19.62 | 0.6796 | **0.270** | **0.360** | **0.547** | **63.3** | 12.22s |
| **B** | MAIR++ Router v2 *(Full, \$0)* | 20.86 *(−0.06)* | 0.7131 *(+0.0127)* | 0.290 | **0.354** | 0.510 | 62.0 | **7.99s** |
| **B** | **MAIR++-Max v3 *(Full, ours, \$0)*** | **21.59** *(+0.67)* | **0.7229** *(+0.0225)* | 0.289 | 0.352 | **0.514** | 60.3 | ~18s |
| **C** | AgenticIR *(ICLR 2025)* | 18.82 | 0.5474 | 0.449 | 0.270 | 0.395 | 48.7 | 63.04s |
| **C** | Original MAIR *(arXiv:2503.09403v2)* | 19.42 | 0.5544 | 0.414 | 0.280 | 0.424 | 51.4 | 35.42s |
| **C** | MAIR++ Phase 2 *(Edge)* | 17.19 | 0.4392 | 0.627 | 0.182 | 0.348 | 31.7 | 1.97s |
| **C** | MAIR++ Phase 3 v1 *(Heuristic, `scene=0.20`)* | 17.63 | 0.4996 | 0.459 | 0.256 | **0.434** | 50.4 | 14.39s |
| **C** | MAIR++ Router v2 *(Full, \$0)* | 18.94 *(−0.48)* | 0.5455 *(−0.0089)* | 0.470 | 0.260 | 0.372 | **49.9** | **11.30s** |
| **C** | **MAIR++-Max v3 *(Full, ours, \$0)*** | **19.19** *(−0.23)* | **0.5505** *(−0.0039)* | 0.464 | 0.259 | 0.366 | 49.4 | ~23s |

*Overall weighted average across all 320 MiO100 images:* Phase 2 Edge `18.43` → P3 v1 `18.99` → P3 v2 `19.13` → Router v1 `19.34` → Router v2 `20.22` → Max v1 `20.45` → Max v2 `20.57` → **Max v3 `20.70 dB / 0.6512 SSIM` (+2.33 dB, BEATS Original MAIR `20.59 / 0.6495` & AgenticIR `20.36`, 16/16 positive combos!)**.

### 2. Adaptive FDiff + DCP Fusion Ablation (`results/phase3_fdiff_ablation.csv`)

| Dataset | Method | `n` | PSNR (Base → Rest) | Gain | SSIM Gain | NIQE (D→R) | BRISQUE (D→R) | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RESIDE_indoor` | DCP Only | 100 | 13.03 → 17.45 | +4.42 | −0.0268 | — | — | 0.192 |
| `RESIDE_indoor` | Adaptive FDiff Only | 100 | 13.03 → 14.93 | +1.89 | +0.0307 | — | — | 0.183 |
| **`RESIDE_indoor`** | **Adaptive FDiff + DCP** | **100** | **13.03 → 19.21** | **+6.18** | **+0.0952** | — | — | **0.367** |
| `RESIDE_outdoor` | DCP Only | 100 | 15.94 → 15.61 | −0.32 | −0.1230 | — | — | 0.201 |
| `RESIDE_outdoor` | Adaptive FDiff Only | 100 | 15.94 → 18.49 | +2.56 | +0.0407 | — | — | 0.195 |
| **`RESIDE_outdoor`** | **Adaptive FDiff + DCP** | **100** | **15.94 → 22.14** | **+6.21** | **+0.0930** | — | — | **0.423** |
| `DeSmoke-LAP` *(real)* | DCP Only | 100 | — *(unpaired)* | — | — | **7.06 → 4.66** | **43.33 → 35.67** | 0.304 |
| `DeSmoke-LAP` *(real)* | Adaptive FDiff + DCP | 100 | — *(unpaired)* | — | — | 7.06 → 5.39 | 43.33 → 36.88 | 0.407 |

### 3. Clean Academic Benchmarks (`results/phase3_clean_full_summary.csv`)

| Subset | `n` | Base → Rest PSNR | Gain (dB) | SSIM (Rest) | SSIM Gain | LPIPS (D→R) | NIQE (D→R) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BSD68_s25` | 68 | 23.95 → **31.36** | **+7.42** | **0.8966** | +0.3403 | 0.484 → **0.090** | 9.80 → 4.07 |
| `BSD68_s30` | 68 | 22.43 → **30.38** | **+7.96** | **0.8761** | +0.3822 | 0.585 → **0.106** | 10.74 → 4.07 |
| `Set14_s25` | 14 | 24.01 → **31.75** | **+7.74** | **0.8907** | +0.3239 | 0.434 → **0.096** | 10.87 → 4.57 |
| `Kodak24_s25` | 24 | 23.88 → **32.81** | **+8.93** | **0.8994** | +0.4100 | 0.562 → **0.102** | 9.81 → 3.59 |
| `Kodak24_q10` | 24 | 28.08 → 26.79 | −1.29 | 0.8017 | +0.0249 | 0.323 → 0.279 | 7.32 → 5.13 |
| `Kodak24_q20` | 24 | 30.35 → 30.09 | −0.25 | 0.8715 | +0.0169 | 0.197 → 0.182 | 5.04 → 4.40 |
| `JPEG29_proxy_q10` | 29 | 27.60 → 26.78 | −0.81 | 0.8005 | +0.0274 | 0.308 → 0.275 | 7.12 → 5.05 |
| `JPEG29_proxy_q20` | 29 | 29.86 → 29.81 | −0.04 | 0.8700 | +0.0168 | 0.186 → 0.175 | 4.93 → 4.35 |

### 4. Stratified MiO100 Ablation (`n=48`, `results/phase2_mio100_ablation_summary.csv`)

| Configuration | PSNR Gain (dB) | SSIM Gain | LPIPS ↓ | NIQE ↓ | Rollbacks | Wilcoxon `p` (PSNR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full MAIR++ (`nriqa`)** | **+0.56 ± 1.74** | **+0.0472** | **0.445** | **7.21** | 11 | — |
| Full (`ref gate`, legacy) | −0.12 ± 1.44 | +0.0006 | 0.503 | 8.12 | 6 | **`0.0011`** |
| − Quality Gate (C4) | +0.26 ± 2.08 | +0.0337 | 0.458 | 7.36 | 0 | **`0.0099`** |
| − Re-detection (C2) | +0.37 ± 1.18 | +0.0444 | 0.447 | 7.20 | 10 | `0.1797` |
| − DCP Expert (C1) | +0.25 ± 1.02 | +0.0407 | 0.449 | 7.24 | 11 | `0.1088` |

---

## Expert Registry

| Expert Key | Model / Algorithm | Stage | Profile | GPU |
| :--- | :--- | :--- | :---: | :---: |
| `fbcnn_jpeg` | FBCNN Blind Color JPEG-CAR | Compression | Full | CUDA |
| `swinir_jpeg` | SwinIR-M JPEG-CAR (in-process CUDA) | Compression | Full/Edge | Optional |
| `opencv_fast_jpeg` | Fast NLM JPEG fallback | Compression | Edge | CPU |
| `restormer_denoise` | Restormer Blind Color Denoise | Imaging | Full | CUDA |
| `restormer_motion_deblur` | Restormer Motion Deblur | Imaging | Full | CUDA |
| `restormer_defocus_deblur` | Restormer Single-Image Defocus Deblur | Imaging | Full | CUDA |
| `swinir_sr` | SwinIR-M ×4 Real-SR (PSNR) | Imaging | Full | CUDA |
| `nafnet_lite_denoise` | NAFNet-Lite Channel Gating | Imaging | Edge | CPU |
| `wiener_deblur` | Wiener Deconvolution **(C13)** | Imaging | Edge | CPU |
| `opencv_denoise` / `opencv_unsharp_deblur` | Classical baselines | Imaging | Fallback | CPU |
| `restormer_derain` | Restormer Deraining | Scene | Full | CUDA |
| `adaptive_fdiff_dcp` | Adaptive FDiff + Sky-Safe DCP **(C14)** | Scene | Full/Edge | CPU |
| `adaptive_fdiff` | Adaptive FDiff Only | Scene | Ablation | CPU |
| `dcp_dehaze` | Dark Channel Prior **(C1)** | Scene | Edge | CPU |
| `freq_derain` | Frequency-Domain Rain Removal | Scene | Edge | CPU |
| `zerodce_nn` | Pretrained Zero-DCE CNN (exposure-adaptive) | Scene | Full | CUDA |
| `zero_dce_lowlight` / `clahe_lowlight` | Classical low-light enhancers | Scene | Edge | CPU |

---

## Quick Start

```powershell
# Clone the active branch
git clone https://github.com/aswinsanthosh2006/MAIR_Project.git
cd MAIR_Project
git checkout phase-2

# Optional: pin caches to your project drive
$env:TORCH_HOME="$PWD\models\torch_cache"
$env:HF_HOME="$PWD\models\hf_cache"
$env:PYIQA_CACHE_DIR="$PWD\models\pyiqa_cache"

# Run single image through the pipeline (HTML report card C7)
python run_pipeline.py --input path/to/image.png --report html

# Generate Before | MAIR++ Output | Ground Truth comparison grid
python scripts/visualize_grid.py --show

# Run Router v2 MiO100 benchmark (auto-resumes)
python scripts/run_phase3_router_eval.py --max-per-combo 20 --router-threshold 0.45
```

> Full setup, dataset download, router training, and benchmark reproduction steps: **[REPLICATION.md](REPLICATION.md)**.

---

## Repository Structure

```text
MAIR_Project/
├── README.md                              ← Project overview & verified results
├── REPLICATION.md                         ← Complete step-by-step replication guide
├── CONTRIBUTIONS.md                       ← C1–C13 detailed contribution notes
├── main.tex                               ← Manuscript source (pending Phase 4 table sync)
├── requirements.txt / requirements_minimal.txt
├── install_phase1_deps.py / install_phase2_deps.py / install_packages.ps1
├── run_pipeline.py / run_desmoke.py / setup_and_demo.py
├── run_ablation.py / run_balanced_ablation.py / run_targeted_ablation.py
├── run_academic_eval.py / run_reside_eval.py / run_massive_eval.py
├── run_smoke_sweep.py / evaluate_desmoke_lap.py / evaluate_synthetic_desmoke.py
├── generate_paper_metrics.py / generate_academic_benchmarks.py
├── test_thresholds.py / test_restormer.py / test_real_world.py / test_my_images.py
├── config/
│   └── thresholds.json                    ← Calibrated stage thresholds [C8]
├── agents/                                ← Multi-agent hierarchy
│   ├── __init__.py
│   ├── base_agent.py
│   ├── expert_agent.py
│   └── restoration_agent.py
├── core/                                  ← Detectors, router & safeguards
│   ├── __init__.py
│   ├── degradation_detector.py            ← Fixed 7-signal physics detector [C3]
│   ├── learned_router.py                  ← MobileNetV3-Small + 6 physics hints [C16]
│   ├── dark_channel_prior.py              ← Dark Channel Prior [C1, C3]
│   ├── quality_gate.py                    ← Quality Gate rollback [C4]
│   ├── spatial_integrity.py               ← Spatial Integrity Guard [C5]
│   ├── iterative_context.py               ← Re-detection context [C2]
│   ├── restoration_context.py             ← Attempt tracking
│   ├── restormer_arch.py                  ← Restormer architecture
│   └── tool_registry.py                   ← Expert metadata & profiles [C11, C17]
├── scheduler/                             ← Three-Stage Reverse-Causal Scheduler
│   ├── __init__.py
│   ├── scheduler.py                       ← Unified Edge/Full/Router scheduler
│   ├── expert_selector.py                 ← Resolution- & confidence-aware ranking [C11]
│   ├── reflection_engine.py               ← ACCEPT / RETRY / ESCALATE logic
│   ├── confidence_policy.py               ← Confidence-tiered filtering [C10]
│   └── voting_scheduler.py                ← Top-2 voting ensemble [C12]
├── experts/                               ← 18 Restoration expert wrappers & runners
│   ├── __init__.py
│   ├── _restormer_runner.py               ← CUDA-cached tiled Restormer runner
│   ├── _swinir_runner.py                  ← CUDA-cached tiled SwinIR runner
│   ├── adaptive_fdiff_expert.py           ← Adaptive FDiff + DCP fusion [C14]
│   ├── fbcnn_jpeg_expert.py               ← Blind color JPEG-CAR
│   ├── zerodce_nn_expert.py               ← Exposure-adaptive Zero-DCE CNN
│   ├── dehaze_expert.py                   ← DCP dehazing [C1]
│   ├── wiener_deblur_expert.py            ← Wiener deconvolution [C13]
│   ├── nafnet_lite_expert.py              ← NAFNet-Lite denoiser
│   ├── deraining_expert.py                ← Frequency-domain deraining
│   ├── deblur_expert.py / denoise_expert.py / sr_expert.py / jpeg_expert.py
│   ├── fastjpeg_expert.py / lowlight_expert.py / zero_dce_expert.py
│   └── swinir_expert.py / unsharp_deblur_expert.py
├── memory/                                ← Case-Based Reasoning [C9]
│   ├── __init__.py
│   ├── case_store.py
│   └── memory_planner.py
├── evaluation/                            ← Metrics, benchmarks & calibration
│   ├── __init__.py
│   ├── no_ref_metrics.py                  ← pyiqa suite (MANIQA/MUSIQ/CLIP-IQA/NIQE/DISTS/LPIPS) [C15]
│   ├── quality_evaluator.py               ← PSNR / SSIM / LPIPS [C6]
│   ├── clinical_evaluator.py              ← Clinical composite metrics
│   ├── eval_mio100.py                     ← Official MiO100 evaluator
│   ├── benchmark.py / benchmark_synthetic.py
│   └── calibrate_thresholds.py / calibrate_unpaired_thresholds.py
├── experiments/                           ← Ablations & expert comparisons
│   ├── __init__.py
│   ├── run_ablation.py
│   ├── compare_experts.py
│   └── test_deblur.py
├── datasets/                              ← Dataset builders & metadata
│   ├── build_clean_benchmarks.py          ← Deterministic clean benchmark builder (seed=42)
│   ├── download_mio100.py                 ← Official MiO100 downloader
│   ├── generate_mio100_degradations.py    ← 16-combo MiO100 generator
│   ├── generate_benchmark.py / generate_synthetic_smoke.py
│   ├── RESIDE/                            ← Dehazing pairs (Indoor/Outdoor)
│   ├── DeSmoke-LAP dataset/               ← Laparoscopic smoke evaluation set
│   ├── academic_subsets/                  ← Legacy evaluation subsets
│   ├── MiO100/                            ← (gitignored) Official MiO100 HQ + Groups A/B/C
│   └── clean_benchmarks/                  ← (gitignored) BSD68/Set14/Kodak24/JPEG29_proxy
├── models/                                ← (gitignored) Pretrained weights & local caches
│   ├── phase3_weights/                    ← Restormer, FBCNN, Zero-DCE weights
│   ├── learned_router/                    ← router_mobilenetv3.pth
│   └── {torch_cache,hf_cache,pyiqa_cache}/
├── scripts/                               ← Phase 2–3 orchestration & visualization
│   ├── run_phase2_suite.py                ← Phase 2 benchmark & ablation runner
│   ├── run_phase3_suite.py                ← Phase 3 FDiff+DCP, clean & heuristic MiO100
│   ├── train_learned_router.py            ← MobileNetV3 + physics router trainer
│   ├── run_phase3_router_eval.py          ← Learned router MiO100 evaluator (resumable)
│   └── visualize_grid.py                  ← Before | Output | GT visual grid generator
├── utils/
│   ├── __init__.py
│   ├── report_generator.py                ← Console + HTML report card [C7]
│   └── visualizer.py                      ← Comparison visualization helpers
├── notebooks/
│   └── MAIR_Demo.ipynb                    ← Interactive demonstration notebook
├── outputs/                               ← Saved comparison PNGs & transient artifacts
└── results/                               ← All verified reports, CSVs & JSONs
    ├── PHASE2_REPORT.md
    ├── PHASE3_REPORT.md
    ├── PHASE3_ROUTER_REPORT.md
    ├── PHASE3_ROUTER_V2_REPORT.md
    ├── GUIDE_PROJECT_REPORT.md
    ├── learned_router_metrics.json
    ├── detector_confusion_matrix_pct.csv
    ├── ablation_summary.csv
    ├── phase2_mio100_ablation_summary.csv
    ├── phase2_clean_benchmarks_summary.csv
    ├── phase3_fdiff_ablation.csv
    ├── phase3_clean_full_summary.csv
    └── mio100_phase3_router_v2_{per_image,by_combo,by_group}.csv
```

---

## Detailed Reports

- [Phase 2 Report (`nriqa` Gate, Clean & MiO100 Edge)](results/PHASE2_REPORT.md)
- [Phase 3 Report (Adaptive FDiff+DCP & Clean Full)](results/PHASE3_REPORT.md)
- [Phase 3 Router v1 Report (`n=320`)](results/PHASE3_ROUTER_REPORT.md)
- [Phase 3 Router v2 Report (`n=320`, latest milestone)](results/PHASE3_ROUTER_V2_REPORT.md)

---

## References

- **Jiang et al.** (2026). *Multi-Agent Image Restoration*. `arXiv:2503.09403v2`, IJCV 2026.
- **Zhu et al.** (2025). *An Intelligent Agentic System for Complex Image Restoration Problems (AgenticIR)*. ICLR 2025.
- **Zamir et al.** (2022). *Restormer: Efficient Transformer for High-Resolution Image Restoration*. CVPR 2022.
- **Liang et al.** (2021). *SwinIR: Image Restoration Using Swin Transformer*. ICCV 2021.
- **Jiang et al.** (2021). *Towards Flexible Blind JPEG Artifacts Removal (FBCNN)*. ICCV 2021.
- **Li et al.** (2020). *Zero-Reference Deep Curve Estimation for Low-Light Enhancement (Zero-DCE)*. CVPR 2020.
- **He, Sun & Tang** (2011). *Single Image Haze Removal Using Dark Channel Prior*. IEEE TPAMI.
