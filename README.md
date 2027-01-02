<div align="center">

# MAIR++ (`MAIR+ v2` / `MAIR++-Max v3` / `Clinical`)
### Zero-LLM Tri-Profile Multi-Agent Image Restoration with Physics-Guided Routing, Adaptive Frequency Dehazing & Consensus Quality Gating

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%206GB-ee4c2c?style=for-the-badge&logo=pytorch)](https://pytorch.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.13-green?style=for-the-badge&logo=opencv)](https://opencv.org)
[![Branch](https://img.shields.io/badge/Branch-phase--2-teal?style=for-the-badge)](https://github.com/aswinsanthosh2006/MAIR_Project/tree/phase-2)
[![API Cost](https://img.shields.io/badge/LLM%20API%20Cost-%240-brightgreen?style=for-the-badge)]()
[![Overleaf](https://img.shields.io/badge/Overleaf-Package%20Ready-47A141?style=for-the-badge&logo=overleaf)](overleaf_package/main.tex)

> **An offline, zero-API-cost, consumer-GPU extension of:**  
> Jiang et al., *"Multi-Agent Image Restoration"*, `arXiv:2503.09403v2` (*IJCV 2026*)  
> Benchmarked directly against **Original MAIR**, **AgenticIR** (*ICLR 2025*), **MoCE-IR** (*CVPR 2025*), and **BioIR5D** (*NeurIPS 2025*) on the **full 1,440-image official MiO100** test set, **RESIDE**, **DeSmoke-LAP**, and deterministic academic benchmarks.

</div>

---

## Key Highlights

- **Zero LLM / \$0 API Cost / 100% Offline:** Replaces cloud-LLM planning loops with a **MobileNetV3-Small + 6 physics-hint multi-label router** (`0.9100` Macro-F1, ~10 ms/img, zero test leakage) and a corrected **7-signal classical detector** (~1 ms/img) — privacy-safe for clinical surgical imagery (`DeSmoke-LAP`).
- **Consumer-GPU & CPU-Only Profiles:** Runs full deep restoration (`MAIR++-Full`) inside **6 GB VRAM** (RTX 3050 Laptop GPU) alongside a zero-weight CPU-only **`MAIR++-Edge`** profile (~2.78 s/img).
- **Full Official MiO100 Benchmark (`n=1,440` — ALL test images: A=640, B=400, C=400):**
  - **Weighted Overall (`n=1,440`):** **`20.44 dB / 0.6459 SSIM`** (`+1.84 dB / +0.1206 SSIM` over degraded `18.59 / 0.5253`; LPIPS `0.376`, MANIQA `0.293`, CLIP-IQA `0.408`, MUSIQ `53.0`) — **beats AgenticIR** (`20.29 dB`, **`+0.15 dB`**) and matches **Original MAIR** (`20.55 dB / 0.6470 SSIM`, **`−0.11 dB / −0.0011 SSIM`**) at **\$0 API cost** on a **6 GB laptop GPU** (median `26.29 s/img`, p95 `45.33 s`).
  - **Group A (`n=640`):** **`20.77 dB / 0.6596 SSIM`** (`−0.25 dB / −0.0119 SSIM` vs Original MAIR `21.02 / 0.6715`).
  - **Group B (`n=400`):** **`21.18 dB / 0.7148 SSIM`** — **beats Original MAIR (`+0.26 dB / +0.0144 SSIM`) AND AgenticIR (`+0.63 dB / +0.0139 SSIM`)!**
  - **Group C (`n=400`):** **`19.17 dB / 0.5550 SSIM`** — **beats Original MAIR SSIM (`0.5550` vs `0.5544`) AND beats AgenticIR PSNR (`+0.35 dB`) & SSIM (`+0.0076`)!**
  - **Combination Coverage:** `10/16` positive PSNR combinations and **`16/16` positive SSIM combinations** across all `1,440` images (stratified `n=320`: `20.70 dB / 0.6512 SSIM`, `16/16` positive PSNR combos).
  - **Standalone CVPR '25 / NeurIPS '25 All-in-One Baselines (`n=80`):** **`MAIR++-Router v2`** outperforms **MoCE-IR** (`CDD11` & `AIO5`, CVPR 2025) and **BioIR5D** (NeurIPS 2025) by **`+1.01` to `+1.62 dB`** and **`+0.043` to `+0.046` SSIM** across **all three groups (A, B, C)**.
- **Adaptive FDiff + Sky-Safe DCP Fusion (`C14`):** **`+6.18 dB / +0.0952 SSIM`** on `RESIDE_indoor` (`n=100`, `0.367 s` CPU) and **`+6.21 dB / +0.0930 SSIM`** on `RESIDE_outdoor` (`n=100`, `0.423 s` CPU), rescuing classical DCP's outdoor sky regression (`−0.32 dB`).
- **Clean Deterministic Denoising (`MAIR++-Full`, `seed=42`):** **`+7.42 dB`** (`BSD68_s25`), **`+7.96 dB`** (`BSD68_s30`), **`+7.74 dB`** (`Set14_s25`), and **`+8.93 dB`** (`Kodak24_s25`), slashing LPIPS to `0.090–0.106`.
- **Statistically Validated Quality Gating (`C4`, `C15`):** Switching from degraded-reference gating to **NR-IQA gating (`nriqa`)** lifts MiO100 ablation gain from `−0.12 dB` to **`+0.56 dB`** (**Wilcoxon `p = 0.0011` PSNR, `p = 0.0025` SSIM**); removing rollback (`C4`) drops gain to `+0.26 dB` (**`p = 0.0099`**). On full `n=1,440`, the consensus gate actively executed **173 rollbacks across 158 images (11.0%)**.
- **Unified Tri-Profile CLI (`--profile edge | full | clinical`):** Single entry point ([`ARCHITECTURE.md`](ARCHITECTURE.md)) switching cleanly between CPU-only `Edge`, 6 GB GPU `Full` (`MAIR++-Max v3`), and deterministic real-time surgical desmoking `Clinical` (`Clinical FDiff+DCP v2`, 15–17 FPS CPU, zero hallucination).
- **Held-Out Unpaired Surgical Smoke (`Augumented_TEST` & unseen `DeSmoke-LAP TLH_16/17`, `n=50` each):** Zero-training **`Clinical FDiff+DCP v2`** achieves the **best NIQE (`4.915 / 5.062`, Wilcoxon `p < 1e-14`)**, **best `FADE*` fog-density proxy (`0.341 / 0.297`)**, and lowest residual smoke (`J_dark = 0.052 / 0.040`) at **15–17 FPS CPU** — outperforming `MoCE-IR CDD11` (CVPR'25) and a newly trained **Residual `DCP-CycleGAN` (`C18`)** on perceptual naturalness without fabricating anatomy.
- **Overleaf-Ready Journal Manuscript & Guide PPTX:** Complete unified package with **13 figures** (7 vector PDFs + 6 real visual grids), **18 tables**, **Algorithm 1**, and **31 verified references** in [`overleaf_package/`](overleaf_package/) and [`MAIRPP_Overleaf_Package.zip`](MAIRPP_Overleaf_Package.zip) (`4.85 MB`), plus a 14-slide presentation at [`results/MAIRPP_Complete_Guide_Presentation.pptx`](results/MAIRPP_Complete_Guide_Presentation.pptx).

---

## Verified Progress: Initial Baseline (`main` @ `2cca0f5`) vs Current (`phase-2` @ `c7f405c`)

| Benchmark / Metric | Previous Baseline (`2cca0f5`) | Current `phase-2` (`c7f405c`) | Improvement |
| :--- | :---: | :---: | :---: |
| **Official `MiO100` (`n=1,440`)** | Not evaluated | **`20.44 dB / 0.6459 SSIM`** *(beats AgenticIR `+0.15 dB`, Orig. MAIR Group B `+0.26 dB`)* | New SOTA parity |
| **Standalone 2025 AIO SOTA (`n=80`)** | Not evaluated | **`+1.01` to `+1.62 dB`** vs MoCE-IR & BioIR5D (Groups A/B/C) | New benchmark |
| **`BSD68` Denoising (`σ=25`)** | `+3.05 dB / +0.1871 SSIM` *(mixed n=172)* | **`+7.42 dB / +0.3403 SSIM / LPIPS 0.090`** *(clean n=68)* | **+4.37 dB** |
| **`Set14` Denoising (`σ=25`)** | `+3.93 dB / +0.2314 SSIM` *(mixed n=32)* | **`+7.74 dB / +0.3239 SSIM / LPIPS 0.096`** *(clean n=14)* | **+3.81 dB** |
| **`Kodak24` Denoising (`σ=25`)** | `−0.85 dB / +0.0656 SSIM` *(mixed n=100)* | **`+8.93 dB / +0.4100 SSIM / LPIPS 0.102`** *(clean n=24)* | **+9.78 dB** |
| **`RESIDE_Indoor` Dehazing** | `+4.68 dB` *(DCP only)* | **`+6.18 dB / +0.0952 SSIM`** *(Adaptive FDiff+DCP)* | **+1.50 dB** |
| **`RESIDE_Outdoor` Dehazing** | `−0.71 dB` *(DCP only)* | **`+6.21 dB / +0.0930 SSIM`** *(Adaptive FDiff+DCP)* | **+6.92 dB** |
| **Noise Detector Recall** | `0.0%` *(rain-vs-noise bug)* | **`95.0%`** *(4-orientation anisotropic fix)* | **+95.0 pp** |
| **Learned Degradation Router** | None | **MobileNetV3-Small + 6 physics hints (`0.9100` Macro-F1)** | New `C16` |
| **Component Ablations** | Broken (identical rows) | **Wilcoxon `p=0.0011` (`nriqa`), `p=0.0099` (`C4`) + Tier 1 + `Max v3`** | Validated |
| **SwinIR Inference** | Broken subprocess (~78s/img) | **In-process CUDA-cached tiled runner (`Real-SR` + `DF2K ×4`)** | Fixed + fast |
| **Manuscript Package** | Legacy draft | **Overleaf-ready folder + 2.02 MB zip (10 real figures)** | Complete |

---

## Architecture

Real-world degradations occur in forward physical order (**Scene → Imaging → Compression**). MAIR++ restores them in **reverse-causal order**:

```text
Degraded Input Image
    │
    ├──► [Edge Profile]  core/degradation_detector.py  (7 physics signals, ~1 ms, CPU)
    └──► [Full Profile]  core/learned_router.py        (MobileNetV3-Small + 6 physics hints, 8 classes, ~10 ms)
                              │
                              ▼
         Three-Stage Reverse-Causal Scheduler  (scheduler/scheduler.py & scripts/run_mairpp_max_v3.py)
         ┌────────────────────────────────────────────────────────────────────────────┐
         │  STAGE 1 — COMPRESSION : fbcnn_jpeg / swinir_jpeg / opencv_fast_jpeg       │
         │  STAGE 2 — IMAGING     : denoise → blur-aware sr → motion / defocus        │
         │  STAGE 3 — SCENE       : rain → haze (FDiff+DCP ↔ MoCE-CDD11)              │
         │                               → lowlight (Zero-DCE ↔ Retinexformer-FiveK)  │
         │                                                                            │
         │  Safeguards: C4/C15 Consensus NR-IQA Quality Gate + Rollback + Drift Cap   │
         │              C5 Spatial Integrity Guard  |  Flat-Image Deblur Guard        │
         │              SR Resolution Guard & Luminance Guard (meanY < 75.0)          │
         │              C2 Monotone Re-Detection (Edge)  |  C8–C12 Thresholds/CBR     │
         └────────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
         Restored Image + Full FR/NR Metrics + HTML Report Card (C7)
         Metrics: PSNR, SSIM, LPIPS, DISTS, NIQE, BRISQUE, MANIQA, MUSIQ, CLIP-IQA
```

*Vector diagram:* [`overleaf_package/figures/fig1_architecture.pdf`](overleaf_package/figures/fig1_architecture.pdf)

<p align="center">
  <img src="overleaf_package/figures/fig2_mio100_qualitative.jpg" width="49%" alt="Official MiO100 Qualitative Restoration Grid"/>
  <img src="overleaf_package/figures/fig5_dehaze_desmoke_qualitative.jpg" width="49%" alt="RESIDE & DeSmoke-LAP Qualitative Dehazing Grid"/>
</p>

---

## Contributions (`C1–C18`)

### Core Framework & Classical Extensions (`C1–C13`)
| ID | Contribution | Module | Purpose |
| :--- | :--- | :--- | :--- |
| **C1** | DCP Dehazing Expert | `experts/dehaze_expert.py`, `core/dark_channel_prior.py` | Physics-based atmospheric haze removal (CPU, zero weights) |
| **C2** | Iterative Re-Detection | `core/iterative_context.py` | Post-stage re-detection with monotone guard |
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

### Phase 2–4 Publication-Level Advances (`C14–C18`)
| ID | Contribution | Module | Key Verified Result |
| :--- | :--- | :--- | :--- |
| **C14** | **Adaptive FDiff + Sky-Safe DCP** | `experts/adaptive_fdiff_expert.py` | `+6.18 / +6.21 dB` on RESIDE Indoor/Outdoor (~0.4s/img CPU) |
| **C15** | **Consensus NR-IQA Quality Gate** | `evaluation/no_ref_metrics.py`, `scripts/run_mairpp_max_v3.py` | Bias-free 4-metric gating (`p=0.0011` vs ref, `p=0.0099` C4) |
| **C16** | **Zero-LLM Multi-Label Router** | `core/learned_router.py`, `scripts/train_learned_router.py` | `MobileNetV3-Small` + 6 physics hints (`0.9100` Macro-F1) |
| **C17** | **Dual-Profile + Arbitration** | `scripts/run_mairpp_max_v3.py`, `core/tool_registry.py` | Blur-aware SR + dual haze (`FDiff+DCP ↔ MoCE-CDD11`) & low-light (`Zero-DCE ↔ Retinexformer-FiveK`) |
| **C18** | **Clinical Mode & DCP-CycleGAN** | `experts/clinical_desmoke_expert.py`, `experts/lap_desmoke_gan_expert.py` | NIQE `4.915 / 5.062`, `FADE*` `0.341 / 0.297`, 15–17 FPS CPU (0-train, non-generative) |

---

## Verified Benchmark Results

### 1. Official MiO100 — Full Benchmark (`n=1,440`) vs Published SOTA

| Group | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MANIQA ↑ | CLIP-IQA ↑ | MUSIQ ↑ | Time / img |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | AgenticIR *(ICLR 2025, LLM)* | 21.04 | 0.6818 | 0.315 | 0.307 | 0.447 | 56.9 | 63.04s\* |
| **A** | Original MAIR *(arXiv:2503.09403v2, LLM)* | 21.02 | 0.6715 | 0.296 | 0.333 | 0.475 | 59.2 | 35.42s\* |
| **A** | `MAIR++-Edge` *(CPU-only, n=160)* | 18.63 | 0.5514 | 0.465 | 0.260 | 0.407 | 45.1 | 2.65s |
| **A** | `MAIR++-Router v2` *(6 GB GPU, n=160)* | 20.53 | 0.6598 | 0.337 | 0.314 | 0.462 | 56.9 | **6.32s** |
| **A** | **`MAIR++-Max v3` *(Full n=640, \$0)*** | **20.77** *(−0.25)* | **0.6596** *(−0.0119)* | 0.352 | 0.303 | 0.430 | 55.1 | 22.39s† |
| **B** | AgenticIR *(ICLR 2025, LLM)* | 20.55 | 0.7009 | 0.307 | 0.320 | 0.465 | 57.6 | 63.04s\* |
| **B** | Original MAIR *(arXiv:2503.09403v2, LLM)* | 20.92 | 0.7004 | 0.279 | 0.354 | 0.508 | 61.0 | 35.42s\* |
| **B** | `MAIR++-Edge` *(CPU-only, n=80)* | 19.27 | 0.5617 | 0.472 | 0.253 | 0.386 | 47.8 | 3.86s |
| **B** | `MAIR++-Router v2` *(6 GB GPU, n=80)* | 20.86 | 0.7131 | 0.290 | **0.354** | **0.510** | **62.0** | **7.99s** |
| **B** | **`MAIR++-Max v3` *(Full n=400, \$0)*** | **21.18** *(+0.26)* | **0.7148** *(+0.0144)* | 0.310 | 0.323 | 0.451 | 56.9 | 23.10s† |
| **C** | AgenticIR *(ICLR 2025, LLM)* | 18.82 | 0.5474 | 0.449 | 0.270 | 0.395 | 48.7 | 63.04s\* |
| **C** | Original MAIR *(arXiv:2503.09403v2, LLM)* | 19.42 | 0.5544 | 0.414 | 0.280 | 0.424 | 51.4 | 35.42s\* |
| **C** | `MAIR++-Edge` *(CPU-only, n=80)* | 17.19 | 0.4392 | 0.627 | 0.182 | 0.348 | 31.7 | 1.97s |
| **C** | `MAIR++-Router v2` *(6 GB GPU, n=80)* | 18.94 | 0.5455 | 0.470 | 0.260 | 0.372 | 49.9 | **11.30s** |
| **C** | **`MAIR++-Max v3` *(Full n=400, \$0)*** | **19.17** *(−0.25)* | **0.5550** *(+0.0006)* | 0.482 | 0.245 | 0.329 | 45.6 | 33.19s† |
| **All** | AgenticIR *(weighted 640/400/400)* | 20.29 | 0.6498 | — | — | — | — | 63.04s\* |
| **All** | Original MAIR *(weighted 640/400/400)* | 20.55 | 0.6470 | — | — | — | — | 35.42s\* |
| **All** | **`MAIR++-Max v3` *(Full n=1,440, \$0)*** | **20.44** | **0.6459** | **0.376** | **0.293** | **0.408** | **53.0** | **26.29s†** |

<sub>\*Published timings from Original MAIR / AgenticIR on workstation GPUs. †Median runtime on RTX 3050 Laptop GPU (means: A `23.16s`, B `39.24s`, C `33.38s`, Overall `30.47s`; p95 `45.33s`; Group B mean includes an isolated OS sleep pause). Degraded input baseline (`n=1,440`): **`18.59 dB / 0.5253 SSIM`**. Stratified `n=320` reference: `20.70 dB / 0.6512 SSIM` (`16/16` positive PSNR combos; see [MAIRPP_MAX_V3_REPORT.md](results/MAIRPP_MAX_V3_REPORT.md)).</sub>

### 2. Full 16-Combination MiO100 Breakdown (`n=1,440`, `results/mio100_mairpp_max_v3_full1440_by_combo.csv`)

| Group | Degradation Combination | PSNR (D→R) | ΔPSNR | SSIM ↑ | ΔSSIM | LPIPS ↓ | NIQE ↓ | MANIQA ↑ | MUSIQ ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A | `dark+noise` | 15.92 → 18.40 | **+2.48** | 0.7099 | +0.2692 | 0.253 | 4.33 | 0.396 | 66.0 |
| A | `defocus blur+haze` | 14.58 → 19.16 | **+4.58** | 0.6800 | +0.1614 | 0.365 | 6.26 | 0.265 | 51.2 |
| A | `defocus blur+jpeg compression artifact` | 24.36 → 23.53 | −0.82 | 0.6623 | +0.0111 | 0.447 | 7.62 | 0.219 | 40.9 |
| A | `motion blur+dark` | 14.81 → 16.57 | **+1.76** | 0.4901 | +0.0128 | 0.321 | 5.21 | 0.249 | 57.3 |
| A | `motion blur+low resolution` | 21.93 → 21.75 | −0.19 | 0.6292 | +0.0298 | 0.387 | 7.19 | 0.249 | 47.6 |
| A | `noise+jpeg compression artifact` | 25.09 → 25.32 | **+0.23** | 0.6629 | +0.0343 | 0.393 | 4.48 | 0.336 | 55.0 |
| A | `rain+haze` | 13.24 → 20.57 | **+7.33** | **0.8435** | +0.2540 | **0.170** | 4.16 | **0.414** | **68.2** |
| A | `rain+low resolution` | 21.06 → 20.85 | −0.21 | 0.5986 | +0.0323 | 0.480 | 7.41 | 0.298 | 54.3 |
| B | `defocus blur+low resolution` | 24.25 → 24.19 | −0.06 | 0.7112 | +0.0526 | 0.402 | 7.43 | 0.272 | 46.1 |
| B | `haze+noise` | 14.29 → 20.47 | **+6.18** | **0.7824** | **+0.4062** | **0.195** | **3.90** | 0.396 | 66.9 |
| B | `motion blur+jpeg compression artifact` | 22.24 → 21.77 | −0.47 | 0.6519 | +0.0146 | 0.366 | 6.60 | 0.214 | 46.7 |
| B | `rain+dark` | 16.60 → 18.28 | **+1.68** | 0.7137 | +0.1453 | 0.278 | 4.67 | **0.411** | **68.0** |
| C | `dark+defocus blur+jpeg compression artifact` | 15.62 → 17.66 | **+2.04** | 0.5477 | +0.0604 | 0.494 | 7.56 | 0.210 | 40.8 |
| C | `haze+motion blur+low resolution` | 14.09 → 18.07 | **+3.98** | 0.5832 | +0.1111 | 0.415 | 6.98 | 0.258 | 48.9 |
| C | `motion blur+defocus blur+noise` | 19.13 → 20.24 | **+1.12** | 0.5106 | +0.2646 | 0.520 | 6.78 | 0.227 | 39.0 |
| C | `rain+noise+low resolution` | 20.76 → 20.70 | −0.06 | 0.5786 | +0.0379 | 0.499 | 7.47 | 0.285 | 53.8 |

**Observed Expert Arbitration & Rollbacks (`n=1,440`):** avg **`2.40` invocations/img**, **`173` rollbacks across `158` images (`11.0%`)** — Haze: `adaptive_fdiff_dcp` **247 (76.7%)** vs `moce_ir_cdd11` **75 (23.3%)**; Low-light: `zerodce_nn` **166 (63.8%)** vs `retinexformer_fivek` **94 (36.2%)**; Blur-aware SR: `swinir_real_sr_psnr` **239 (56.5%)** vs `swinir_classical_sr` **184 (43.5%)**. Other accepted selections: `restormer_denoise` (499), `restormer_motion_deblur` (424), `fbcnn_jpeg` (283), `restormer_derain` (269), `restormer_defocus_deblur` (217).

### 3. Standalone CVPR '25 / NeurIPS '25 All-in-One Baselines (`n=80`, `results/sota_aio_probe_mio100.csv`)

| Group | `n` | Base PSNR | `MoCE-IR CDD11` *(CVPR'25)* | `MoCE-IR AIO5` *(CVPR'25)* | `BioIR5D` *(NeurIPS'25)* | **`MAIR++-Router v2` *(ours, \$0)*** | Margin vs Best AIO |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | 40 | 19.48 | 19.49 / 0.6019 *(3.46s)* | 18.74 / 0.6185 *(4.49s)* | 19.30 / 0.6152 *(8.86s)* | **21.11 / 0.6619** *(7.10s)* | **+1.62 dB** |
| **B** | 20 | 20.29 | 16.20 / 0.5937 *(3.56s)* | 20.13 / 0.7276 *(4.70s)* | 20.50 / 0.7257 *(9.32s)* | **21.94 / 0.7702** *(9.17s)* | **+1.45 dB** |
| **C** | 20 | 17.60 | 14.69 / 0.5062 *(3.57s)* | 18.84 / 0.5904 *(4.68s)* | 17.80 / 0.5763 *(9.33s)* | **19.85 / 0.6359** *(12.97s)* | **+1.01 dB** |

### 4. Adaptive FDiff + DCP Fusion & Clinical Surgical Smoke (`RESIDE` & `DeSmoke-LAP`)

| Dataset | Method | `n` | PSNR (D→R) | ΔPSNR | ΔSSIM | NIQE (D→R) | BRISQUE (D→R) | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RESIDE_indoor` | DCP Only (`C1`) | 100 | 13.03 → 17.45 | +4.42 | −0.0268 | — | — | 0.192 |
| `RESIDE_indoor` | Adaptive FDiff Only | 100 | 13.03 → 14.93 | +1.89 | +0.0307 | — | — | 0.183 |
| **`RESIDE_indoor`** | **Adaptive FDiff + DCP (`C14`)** | **100** | **13.03 → 19.21** | **+6.18** | **+0.0952** | — | — | **0.367** |
| `RESIDE_outdoor` | DCP Only (`C1`) | 100 | 15.94 → 15.61 | −0.32 | −0.1230 | — | — | 0.201 |
| `RESIDE_outdoor` | Adaptive FDiff Only | 100 | 15.94 → 18.49 | +2.56 | +0.0407 | — | — | 0.195 |
| **`RESIDE_outdoor`** | **Adaptive FDiff + DCP (`C14`)** | **100** | **15.94 → 22.14** | **+6.21** | **+0.0930** | — | — | **0.423** |
| `DeSmoke-LAP` *(real)* | DCP Only (`C1`) | 100 | — *(unpaired)* | — | — | **7.06 → 4.66** | **43.33 → 35.67** | 0.304 |
| `DeSmoke-LAP` *(real)* | Adaptive FDiff Only | 100 | — *(unpaired)* | — | — | 7.06 → 5.26 | 43.33 → 36.25 | 0.195 |
| `DeSmoke-LAP` *(real)* | Adaptive FDiff + DCP (`C14`) | 100 | — *(unpaired)* | — | — | 7.06 → 5.39 | 43.33 → 36.88 | 0.407 |
| `DeSmoke-LAP` *(full real)* | Full `MAIR++` | 3,000 | — *(unpaired)* | — | — | — | **45.09 → 35.89** *(↓9.20)* | 0.20 |
| `DeSmoke` *(full synth)* | Full `MAIR++` | 3,000 | **11.64 → 17.59** | **+5.96** | +0.0130 | — | — | 1.03 |

**Synthetic Smoke Intensity Sweep (`smoke_sweep_results.csv`, DCP):**

| Smoke Intensity | PSNR (dB) ↑ | SSIM ↑ | NIQE ↓ | Edge Intensity |
| :---: | :---: | :---: | :---: | :---: |
| 10% | 21.11 | 0.8393 | 6.60 | 30.34 |
| 20% | 16.58 | 0.7463 | 5.72 | 42.41 |
| 30% | 17.15 | 0.7492 | 5.12 | 52.96 |
| 40% | 17.77 | 0.7581 | 4.97 | 54.40 |

### 4b. Held-Out Unpaired Surgical Smoke Benchmarks (`--profile clinical` & `C18`)

> **Why no PSNR / SSIM here?** Both surgical corpora are **unpaired** (mean NCC = `−0.006 ± 0.227`, `0/50 > 0.5` — same filenames show completely different camera views/tools). Comparing them pixel-by-pixel with PSNR/SSIM is mathematically invalid, so we evaluate strictly with No-Reference IQA (`NIQE`, `BRISQUE`, `PIQE`, `FADE*` fog-density proxy, `MANIQA`, `MUSIQ`, `CLIP-IQA`) and residual dark-channel smoke (`J_dark`).

| Split (`n=50` unseen) | Method | NIQE ↓ | BRISQUE ↓ | PIQE ↓ | `FADE*` ↓ | MANIQA ↑ | MUSIQ ↑ | CLIP ↑ | `J_dark` ↓ | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Aug_TEST`** | Hazy Input | 6.957 | 39.371 | 50.764 | 0.985 | 0.187 | 32.671 | 0.426 | 0.301 | — |
| **`Aug_TEST`** | `DCP Only (C1)` | 5.732 | 33.961 | 42.765 | 0.426 | 0.201 | 33.312 | 0.452 | 0.061 | 0.044 |
| **`Aug_TEST`** | `Adaptive FDiff` | 5.675 | 31.379 | 35.946 | 0.694 | **0.209** | **35.845** | 0.482 | 0.241 | 0.024 |
| **`Aug_TEST`** | `FDiff+DCP (C14)` | 5.641 | 33.350 | 40.471 | 0.576 | 0.206 | 33.974 | 0.466 | 0.157 | 0.061 |
| **`Aug_TEST`** | **`Clinical FDiff+DCP v2` (0-train, CPU)** | **4.915** | 29.527 | 32.038 | **0.341** | 0.207 | 34.802 | **0.502** | **0.052** | 0.060 |
| **`Aug_TEST`** | `MoCE-IR CDD11` *(CVPR'25)* | 6.872 | 37.615 | 51.420 | 0.585 | 0.188 | 34.323 | 0.432 | 0.164 | 0.244 |
| **`Aug_TEST`** | `DCP-CycleGAN (Aug, C18)` | 7.556 | 28.339 | 21.621 | 0.583 | 0.192 | 31.921 | 0.379 | 0.143 | 0.018 |
| **`Aug_TEST`** | `DCP-CycleGAN (DSL-FT, C18)` | 7.814 | **19.659** | **19.696** | 0.573 | 0.174 | 30.791 | 0.449 | 0.132 | **0.015** |
| *`Aug_TEST`* | *Clear Reference (unpaired)* | *6.820* | *36.891* | *57.923* | *0.629* | *0.237* | *39.344* | *0.446* | *0.135* | — |
| **`TLH_16/17`** | Hazy Input | 7.422 | 32.807 | 40.656 | 0.753 | 0.226 | 38.931 | 0.484 | 0.252 | — |
| **`TLH_16/17`** | `DCP Only (C1)` | 6.085 | 29.351 | 32.452 | 0.371 | **0.236** | 39.290 | 0.534 | 0.052 | 0.050 |
| **`TLH_16/17`** | `Adaptive FDiff` | 5.725 | 26.618 | 30.345 | 0.580 | 0.224 | **42.083** | 0.528 | 0.209 | 0.021 |
| **`TLH_16/17`** | `FDiff+DCP (C14)` | 5.817 | 28.112 | 30.188 | 0.483 | 0.231 | 40.837 | **0.535** | 0.132 | 0.064 |
| **`TLH_16/17`** | **`Clinical FDiff+DCP v2` (0-train, CPU)** | **5.062** | 25.303 | 25.660 | **0.297** | 0.224 | 39.799 | 0.510 | **0.040** | 0.066 |
| **`TLH_16/17`** | `MoCE-IR CDD11` *(CVPR'25)* | 7.123 | 31.623 | 39.095 | 0.577 | 0.229 | 39.918 | 0.509 | 0.182 | 0.197 |
| **`TLH_16/17`** | `DCP-CycleGAN (Aug, C18)` | 7.342 | 26.065 | 21.546 | 0.470 | 0.227 | 39.441 | 0.454 | 0.122 | 0.015 |
| **`TLH_16/17`** | `DCP-CycleGAN (DSL-FT, C18)` | 7.316 | **18.854** | **19.821** | 0.451 | 0.221 | 38.452 | 0.489 | 0.107 | **0.014** |
| *`TLH_16/17`* | *Clear Reference (unpaired)* | *7.155* | *32.583* | *44.034* | *0.532* | *0.261* | *42.197* | *0.512* | *0.144* | — |

<sub>*`FADE*` is a local fog-density proxy (not MATLAB `fade.m`). Honest finding: `DCP-CycleGAN (DSL-FT)` lowers BRISQUE/PIQE but raises NIQE (`7.81/7.32`), leaving mild haze/grain on extreme white-out frames. **Ethics:** `Clinical FDiff+DCP v2` is strictly non-generative, deterministic physics (zero fabricated anatomy, 100% offline), and is a research prototype (not FDA/CE-cleared for live OR use).</sub>

<p align="center">
  <img src="results/visual_grids/hazy_vs_mairpp_final.jpg" width="60%" alt="MAIR++ Clinical Before vs After (Initial Hazy Input vs Clinical FDiff+DCP v2)"/>
</p>

### 5. Clean Academic Benchmarks (`seed=42`, `results/phase3_clean_full_summary.csv`)

| Subset | `n` | Base → Full PSNR | Full ΔPSNR | Edge ΔPSNR | Full SSIM | LPIPS (D→R) | NIQE (D→R) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BSD68_s25` | 68 | 23.95 → **31.36** | **+7.42** | +1.12 | **0.8966** | 0.484 → **0.090** | 9.80 → 4.07 |
| `BSD68_s30` | 68 | 22.43 → **30.38** | **+7.96** | +1.85 | **0.8761** | 0.585 → **0.106** | 10.74 → 4.07 |
| `Set14_s25` | 14 | 24.01 → **31.75** | **+7.74** | +2.53 | **0.8907** | 0.434 → **0.096** | 10.87 → 4.57 |
| `Kodak24_s25` | 24 | 23.88 → **32.81** | **+8.93** | +3.37 | **0.8994** | 0.562 → **0.102** | 9.81 → 3.59 |
| `Kodak24_q10` | 24 | 28.08 → 26.79 | −1.29 | −0.41 | 0.8017 | 0.323 → 0.279 | 7.32 → 5.13 |
| `Kodak24_q20` | 24 | 30.35 → 30.09 | −0.25 | −2.00 | 0.8715 | 0.197 → 0.182 | 5.04 → 4.40 |
| `JPEG29_proxy_q10`\* | 29 | 27.60 → 26.78 | −0.81 | −0.70 | 0.8005 | 0.308 → 0.275 | 7.12 → 5.05 |
| `JPEG29_proxy_q20`\* | 29 | 29.86 → 29.81 | −0.04 | −2.22 | 0.8700 | 0.186 → 0.175 | 4.93 → 4.35 |

<sub>\*Deterministic JPEG proxy built to replace corrupted legacy `LIVE1_subset` files verified to contain AWGN (`σ=17.24`) rather than JPEG blocks.</sub>

### 6. Perception Diagnostics (Classical Detector & Learned Router)

**Fixed 4-Orientation Classical Detector Confusion Matrix (`%`, `results/detector_confusion_matrix_pct.csv`):**

| Dataset Class | Blur | Noise | JPEG | Low-Light | Haze | Rain | SR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `blur` (`GoPro_subset`, `n=54`) | **96.3** | 0.0 | 0.0 | 0.0 | 1.9 | 1.9 | 0.0 |
| `noise` (`BSD68_subset`, `n=100`) | 0.0 | **95.0** | 0.0 | 0.0 | 0.0 | 5.0 | 0.0 |
| `jpeg` (`LIVE1_subset`\*, `n=35`) | 0.0 | **94.3** | 0.0 | 0.0 | 0.0 | 5.7 | 0.0 |
| `lowlight` (`LOL_subset`, `n=54`) | 0.0 | 0.0 | 0.0 | **72.2** | 0.0 | 1.9 | 25.9 |
| `haze` (`RESIDE_subset`, `n=54`) | 0.0 | 0.0 | 0.0 | 0.0 | **100.0** | 0.0 | 0.0 |

**Zero-LLM `MobileNetV3-Small` + 6 Physics-Hint Router (`results/learned_router_metrics.json`, zero test leakage):**

| Class | Precision | Recall | F1 | Class | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| SR | 0.9810 | 0.9904 | **0.9856** | Haze | 0.9143 | 0.9897 | **0.9505** |
| Rain | 0.9773 | 0.9773 | **0.9773** | Denoise | 0.9709 | 0.9259 | **0.9479** |
| JPEG | 1.0000 | 0.9554 | **0.9772** | Motion Blur | 0.8684 | 0.7021 | 0.7765 |
| Defocus Blur | 0.9646 | 0.9397 | **0.9520** | Low-Light | 0.6525 | 0.7857 | 0.7130 |
| **Macro Average (8 classes)** | — | — | **0.9100** | | | | |

### 7. Statistical Ablation Studies

**Phase 2 Framework Ablation (`n=48`, `results/phase2_mio100_ablation_summary.csv`):**

| Configuration | ΔPSNR (dB) | ΔSSIM | LPIPS ↓ | NIQE ↓ | Rollbacks | Wilcoxon `p` (PSNR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full MAIR++ (`nriqa`)** | **+0.56 ± 1.74** | **+0.0472** | **0.445** | 7.21 | 11 | — |
| Full (`ref gate`, legacy) | −0.12 ± 1.44 | +0.0006 | 0.503 | 8.12 | 6 | **`0.0011`** |
| − Quality Gate (`C4`) | +0.26 ± 2.08 | +0.0337 | 0.458 | 7.36 | 0 | **`0.0099`** |
| − Re-detection (`C2`) | +0.37 ± 1.18 | +0.0444 | 0.447 | 7.20 | 10 | `0.1797` |
| − DCP Expert (`C1`) | +0.25 ± 1.02 | +0.0407 | 0.449 | 7.24 | 11 | `0.1088` |
| − CaseStore (`C9`) | +0.57 ± 1.74 | +0.0485 | 0.447 | 7.21 | 11 | `0.3173` |

**Tier 1 Consensus Gating & Threshold Calibration (`n=60`, `results/tier1_gating_ablation_summary.csv`):**

| Variant | PSNR (D→R) | ΔPSNR | SSIM ↑ | LPIPS ↓ | MUSIQ ↑ | Rollbacks | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Router_v2` (baseline) | 19.99 → 21.17 | +1.18 | 0.7016 | 0.308 | 59.7 | 2 | 8.45 |
| `T1_ens` (consensus gate) | 19.99 → 21.26 | +1.28 | 0.7040 | 0.306 | 59.8 | 13 | 21.66 |
| `T1_alpha` (+ α-blending) | 19.99 → 21.26 | +1.27 | 0.7025 | 0.305 | 59.7 | 4 | 34.99 |
| **`T1_cal` (+ calibrated τ)** | **19.99 → 21.55** | **+1.56** | **0.7135** | **0.293** | **60.2** | 5 | 38.59 |

**`MAIR++-Max v3` Component Ablation (`n=32 × 7`, `results/max_v3_ablation_summary.csv`):**

| Configuration | PSNR ↑ | ΔGain | Δ vs Full | SSIM ↑ | Rollbacks | Wilcoxon `p` | Cohen's `d` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full `MAIR++-Max v3`** | **22.51** | **+3.00** | — | 0.7387 | 2 | — | — |
| − `MoCE-IR CDD11` | 22.11 | +2.59 | **−0.40** | 0.7367 | 2 | `0.3173` | −0.177 |
| − Consensus NR-IQA Gate | 22.12 | +2.61 | **−0.39** | 0.7406 | 0 | `0.4652` | −0.171 |
| − Blur-Aware Classical SR | 22.29 | +2.77 | **−0.22** | 0.7311 | 2 | **`0.0796`** | **−0.363** |
| − Adaptive FDiff+DCP | 22.49 | +2.97 | −0.02 | 0.7407 | 3 | `0.9165` | −0.032 |
| − Luminance Guard | 22.51 | +3.00 | −0.00 | 0.7387 | 2 | `0.3173` | −0.177 |
| − `Retinexformer-FiveK` | 22.53 | +3.01 | +0.02 | 0.7415 | 2 | `0.5930` | +0.167 |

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
| `swinir_real_sr_psnr` | SwinIR-M ×4 Real-SR BSRGAN (PSNR) | Imaging | Full | CUDA |
| `swinir_classical_sr` | SwinIR-M ×4 Classical DF2K *(motion+LR)* | Imaging | Full | CUDA |
| `nafnet_lite_denoise` | NAFNet-Lite Channel Gating | Imaging | Edge | CPU |
| `wiener_deblur` | Blind Wiener Deconvolution **(C13)** | Imaging | Edge | CPU |
| `opencv_denoise` / `opencv_unsharp_deblur` | Classical baselines | Imaging | Fallback | CPU |
| `restormer_derain` | Restormer Deraining | Scene | Full | CUDA |
| `adaptive_fdiff_dcp` | Adaptive FDiff + Sky-Safe DCP **(C14)** | Scene | Full/Edge | CPU |
| `adaptive_fdiff` | Adaptive FDiff Only | Scene | Ablation | CPU |
| `dcp_dehaze` | Dark Channel Prior **(C1)** | Scene | Edge | CPU |
| `moce_ir_cdd11` | MoCE-IR-S CDD11 *(CVPR 2025, dual haze)* | Scene | Full | CUDA |
| `freq_derain` | Frequency-Domain Rain Removal | Scene | Edge | CPU |
| `zerodce_nn` | Pretrained Zero-DCE CNN *(dual low-light)* | Scene | Full | CUDA |
| `retinexformer_fivek` | Retinexformer-FiveK *(ICCV 2023, dual low-light)* | Scene | Full | CUDA |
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

# Run single image through any unified MAIR++ profile (Edge / Full / Clinical)
python run_pipeline.py --input path/to/image.png --profile edge
python run_pipeline.py --input path/to/image.png --profile full --report html
python run_pipeline.py --input path/to/surgical_frame.png --profile clinical

# Generate Before | MAIR++ Output | Ground Truth comparison grid
python scripts/visualize_grid.py --show

# Run MAIR++-Max v3 on official MiO100 (--max-per-combo 0 for full 1,440; auto-resumes)
python scripts/run_mairpp_max_v3.py --max-per-combo 0 --tag mairpp_max_v3_full1440
```

> Full setup, dataset download, router training, and benchmark reproduction steps: **[REPLICATION.md](REPLICATION.md)**.

---

## Repository Structure

```text
MAIR_Project/
├── README.md                              ← Project overview & all verified results
├── REPLICATION.md                         ← Complete step-by-step replication guide
├── CONTRIBUTIONS.md                       ← Detailed C1–C13 contribution notes
├── main.tex                               ← Synced manuscript source (booktabs tables)
├── paper_overleaf_final.tex               ← Single-file standalone LaTeX manuscript
├── MAIRPP_Overleaf_Package.zip            ← Ready-to-upload Overleaf zip (4.85 MB)
├── ARCHITECTURE.md                        ← Final unified tri-profile structure map
├── overleaf_package/                      ← Complete Overleaf journal manuscript folder
│   ├── main.tex                           ← Unified serif manuscript (13 figs, 18 tables, 31 refs)
│   ├── README_OVERLEAF.txt                ← Upload & compile instructions
│   └── figures/                           ← 7 vector PDFs + 3 real qualitative grids
├── requirements.txt / requirements_minimal.txt
├── install_phase1_deps.py / install_phase2_deps.py / install_packages.ps1
├── run_pipeline.py / run_desmoke.py / setup_and_demo.py
├── run_ablation.py / run_balanced_ablation.py / run_targeted_ablation.py
├── run_academic_eval.py / run_reside_eval.py / run_massive_eval.py
├── run_smoke_sweep.py / evaluate_desmoke_lap.py / evaluate_synthetic_desmoke.py
├── config/thresholds.json                 ← Calibrated stage thresholds [C8]
├── agents/                                ← Multi-agent hierarchy (Base, Expert, Restoration)
├── core/                                  ← Detectors, router & safeguards
│   ├── degradation_detector.py            ← Fixed 7-signal physics detector (Immerkaer + 4-orient rain) [C3]
│   ├── learned_router.py                  ← MobileNetV3-Small + 6 physics hints [C16]
│   ├── dark_channel_prior.py              ← Dark Channel Prior [C1, C3]
│   ├── quality_gate.py                    ← Quality Gate rollback [C4]
│   ├── spatial_integrity.py               ← Spatial Integrity Guard [C5]
│   ├── iterative_context.py               ← Monotone re-detection context [C2]
│   ├── restoration_context.py             ← Attempt tracking
│   ├── restormer_arch.py                  ← Restormer architecture
│   └── tool_registry.py                   ← Expert metadata & profiles [C11, C17]
├── scheduler/                             ← Three-Stage Reverse-Causal Scheduler
│   ├── scheduler.py                       ← Unified Edge/Full/Router scheduler
│   ├── expert_selector.py                 ← Resolution- & confidence-aware ranking [C11]
│   ├── reflection_engine.py               ← ACCEPT / RETRY / ESCALATE logic
│   ├── confidence_policy.py               ← Confidence-tiered filtering [C10]
│   └── voting_scheduler.py                ← Top-2 voting ensemble [C12]
├── experts/                               ← Restoration expert wrappers & cached runners
│   ├── _restormer_runner.py               ← CUDA-cached tiled Restormer runner
│   ├── _swinir_runner.py                  ← CUDA-cached tiled SwinIR (Real-SR & DF2K ×4)
│   ├── _sota_aio_runner.py                ← MoCE-IR & BioIR5D local runner
│   ├── _specialists_v3_runner.py          ← Retinexformer-FiveK / NAFNet-GoPro runner
│   ├── adaptive_fdiff_expert.py           ← Adaptive FDiff + sky-safe DCP fusion [C14]
│   ├── fbcnn_jpeg_expert.py               ← Blind color JPEG-CAR
│   ├── zerodce_nn_expert.py               ← Exposure-adaptive Zero-DCE CNN
│   ├── dehaze_expert.py                   ← DCP dehazing [C1]
│   ├── wiener_deblur_expert.py            ← Blind Wiener deconvolution [C13]
│   └── {nafnet_lite,deraining,deblur,denoise,sr,jpeg,fastjpeg,lowlight,zero_dce,swinir,unsharp_deblur}_expert.py
├── memory/                                ← Case-Based Reasoning (case_store.py, memory_planner.py) [C9]
├── evaluation/                            ← pyiqa NR-IQA [C15], LPIPS [C6], MiO100 & calibration
├── experiments/                           ← Ablations & expert comparisons
├── datasets/                              ← Dataset builders, RESIDE, DeSmoke-LAP, MiO100 (gitignored)
├── models/                                ← (gitignored) Pretrained weights & local caches
├── scripts/                               ← Evaluation, training, table & visualization scripts
│   ├── run_phase2_suite.py                ← Phase 2 benchmark & ablation runner
│   ├── run_phase3_suite.py                ← Phase 3 FDiff+DCP, clean & heuristic MiO100
│   ├── train_learned_router.py            ← MobileNetV3 + 6 physics hints trainer
│   ├── run_phase3_router_eval.py          ← Router v1/v2 MiO100 evaluator
│   ├── probe_sota_aio_mio100.py           ← MoCE-IR & BioIR5D benchmark probe
│   ├── probe_v3_specialists.py            ← Retinexformer & NAFNet-GoPro probe
│   ├── run_mairpp_max_eval.py             ← MAIR++-Max v1/v2 evaluator
│   ├── run_mairpp_max_v3.py               ← MAIR++-Max v3 full 1,440 evaluator (resumable)
│   ├── run_tier1_gating_ablation.py       ← Isolated Tier 1 gating & calibration ablation
│   ├── run_max_v3_ablation.py             ← Max v3 paired Wilcoxon + Cohen's d ablation
│   ├── generate_latex_tables.py           ← Auto-generates booktabs LaTeX tables from CSVs
│   └── visualize_grid.py                  ← Before | Output | GT visual grid generator
├── utils/                                 ← HTML report card [C7] & visualization helpers
├── notebooks/MAIR_Demo.ipynb              ← Interactive demonstration notebook
├── outputs/                               ← Saved comparison PNGs & transient artifacts
└── results/                               ← All verified reports, CSVs & JSONs
```

---

## Detailed Reports

- **[Unified System Architecture (`ARCHITECTURE.md`)](ARCHITECTURE.md)**
- **[Complete Guide Presentation (`PPTX`, 14 slides)](results/MAIRPP_Complete_Guide_Presentation.pptx)**
- **[Held-Out Clinical Surgical Smoke Report (`C18` + `Clinical FDiff+DCP v2`)](results/DESMOKE_C18_REPORT.md)**
- [Augmented Surgical Dataset Analysis (`Augumented Data set`)](results/AUGMENTED_DATASET_ANALYSIS.md)
- **[Full Official MiO100 Report (`MAIR++-Max v3`, `n=1,440`)](results/MAIRPP_MAX_V3_FULL1440_REPORT.md)**
- [Stratified MiO100 Report (`MAIR++-Max v3`, `n=320`)](results/MAIRPP_MAX_V3_REPORT.md)
- [`MAIR++-Max v2` Report (`n=320`)](results/MAIRPP_MAX_V2_REPORT.md)
- [`MAIR++-Max v1` Report (`n=320`)](results/MAIRPP_MAX_REPORT.md)
- [Tier 1 Gating & Threshold Calibration Ablation (`n=60`)](results/TIER1_GATING_ABLATION_REPORT.md)
- [Complete Project Summary & Replication Guide](results/GUIDE_PROJECT_REPORT.md)
- [Phase 3 Router v2 Report (`n=320`)](results/PHASE3_ROUTER_V2_REPORT.md)
- [Phase 3 Router v1 Report (`n=320`)](results/PHASE3_ROUTER_REPORT.md)
- [Phase 3 Report (Adaptive FDiff+DCP & Clean Full)](results/PHASE3_REPORT.md)
- [Phase 2 Report (`nriqa` Gate, Clean & MiO100 Edge)](results/PHASE2_REPORT.md)

---

## References

- **Jiang et al.** (2026). *Multi-Agent Image Restoration*. `arXiv:2503.09403v2`, *IJCV* 2026.
- **Zhu et al.** (2025). *An Intelligent Agentic System for Complex Image Restoration Problems (AgenticIR)*. *ICLR* 2025.
- **Zamfir et al.** (2025). *Complexity Experts are Task-Discriminative Learners for Any Image Restoration (MoCE-IR)*. *CVPR* 2025.
- **Cui, Ren & Knoll** (2025). *Bio-Inspired Image Restoration (BioIR)*. *NeurIPS* 2025.
- **Rejiram, Ameer & Deepak** (2026). *TSWaOA–CGAGANet: Trend Factor Smoothing Walrus Optimized Cycle Generative Adversarial Gated Aggregation Network for Dehazing Laparoscopic Images*. *Eur. Phys. J. Plus*, 141(3), Art. 310.
- **Cai et al.** (2023). *Retinexformer: One-Stage Retinex-Based Transformer for Low-Light Image Enhancement*. *ICCV* 2023.
- **Zamir et al.** (2022). *Restormer: Efficient Transformer for High-Resolution Image Restoration*. *CVPR* 2022.
- **Liang et al.** (2021). *SwinIR: Image Restoration Using Swin Transformer*. *ICCV* 2021.
- **Jiang et al.** (2021). *Towards Flexible Blind JPEG Artifacts Removal (FBCNN)*. *ICCV* 2021.
- **Li et al.** (2020). *Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement (Zero-DCE)*. *CVPR* 2020.
- **He, Sun & Tang** (2011). *Single Image Haze Removal Using Dark Channel Prior*. *IEEE TPAMI*, 33(12):2341–2353.
