# MAIR++ Final Unified System Structure

This document defines the canonical, unified entry points and module layout for **MAIR++** (branch `phase-2` and `main`). Legacy Phase-1 helper scripts remain in the repository root for historical reproducibility and are **not** required for running the unified system.

---

## 1. Single Unified Entry Point (`run_pipeline.py`)

All three deployment profiles share one CLI with zero cloud APIs and 100% offline execution:

| Profile | Command | Hardware | Perception | Primary Experts | Quality Gate | Typical Speed |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Edge** | `python run_pipeline.py --input <img> --profile edge` | CPU-only (0 weights) | 7-signal physics (`core/degradation_detector.py`, ~1 ms) | `opencv_fast_jpeg`, `nafnet_lite_denoise`, `wiener_deblur`, `freq_derain`, `adaptive_fdiff_dcp`, `clahe_lowlight` | NR-IQA rollback + C2 monotone re-detection | ~2.8 s/img |
| **Full** | `python run_pipeline.py --input <img> --profile full` | 6 GB Consumer GPU | `MobileNetV3-Small` + 6 physics hints (`core/learned_router.py`, 0.9100 F1, ~10 ms) | `fbcnn_jpeg`, `restormer_*`, `swinir_*`, `zerodce_nn`, `adaptive_fdiff_dcp` | Consensus 4-metric NR-IQA + drift cap + Spatial Guard | ~8 s/img (`Router v2`) |
| **Clinical** | `python run_pipeline.py --input <img> --profile clinical` | CPU-only (0 weights) | Direct Stage-3 surgical desmoking (bypasses false 256×256 SR & blur triggers) | `clinical_desmoke_v2` (neutral-anchored DCP + FFT veil + glint guard + mild CLAHE) | NR-IQA clinical report (no PSNR/SSIM on unpaired data) | ~0.06 s/frame (15–17 FPS) |

> **Full `MAIR++-Max v3` MiO100 Benchmark Runner (with dual-expert arbitration):**  
> `python scripts/run_mairpp_max_v3.py --max-per-combo 0 --tag mairpp_max_v3_full1440`

---

## 2. Canonical Package Architecture

```text
MAIR_Project/
├── run_pipeline.py                # Unified CLI (--profile edge | full | clinical)
├── ARCHITECTURE.md                # This unified architecture map
├── README.md                      # Executive overview, all tables & visual proofs
├── REPLICATION.md                 # Step-by-step reproduction guide
├── MAIRPP_Overleaf_Package.zip    # Upload-ready Overleaf manuscript (13 figs, 18 tables)
├── overleaf_package/              # Source LaTeX manuscript + verified figures (fig1–fig13)
├── config/
│   └── thresholds.json            # Calibrated activation thresholds (C8)
├── core/                          # Perception, priors & safety guards
│   ├── degradation_detector.py    # Fixed 7-signal detector (Immerkaer + 4-orient rain) [C3]
│   ├── learned_router.py          # MobileNetV3-Small + 6 physics hints [C16]
│   ├── dark_channel_prior.py      # Dark Channel Prior primitives [C1, C3]
│   ├── quality_gate.py            # Deterministic rollback safety gate [C4]
│   ├── spatial_integrity.py       # Output geometry integrity guard [C5]
│   ├── iterative_context.py       # Monotone inter-stage re-detection [C2]
│   └── tool_registry.py           # Unified expert registry & PROFILE_PREFERRED_EXPERTS
├── scheduler/                     # Reverse-causal Three-Stage Scheduler
│   ├── scheduler.py               # Unified Compression → Imaging → Scene loop
│   ├── expert_selector.py         # Resolution- & budget-aware ranking [C11]
│   ├── confidence_policy.py       # Confidence-tiered candidate policy [C10]
│   ├── voting_scheduler.py        # Top-2 voting ensemble [C12]
│   └── reflection_engine.py       # ACCEPT / RETRY / ESCALATE controller
├── experts/                       # Restoration specialists & CUDA-cached tiled runners
│   ├── clinical_desmoke_expert.py # Clinical FDiff+DCP v2 (0-train, 15–17 FPS CPU) [C18]
│   ├── lap_desmoke_gan_expert.py  # Residual DCP-CycleGAN (research baseline) [C18]
│   ├── adaptive_fdiff_expert.py   # Adaptive FDiff + sky-safe DCP fusion [C14]
│   ├── wiener_deblur_expert.py    # Blind FFT Wiener deconvolution [C13]
│   ├── dehaze_expert.py           # Classical DCP [C1]
│   ├── _restormer_runner.py       # Tiled CUDA Restormer specialists
│   ├── _swinir_runner.py          # Tiled CUDA SwinIR (Real-SR & DF2K ×4)
│   ├── _sota_aio_runner.py        # MoCE-IR & BioIR5D local benchmark runner
│   └── _specialists_v3_runner.py  # Retinexformer-FiveK / NAFNet-GoPro runner
├── memory/                        # CaseStore CBR retrieval & planning [C9]
├── evaluation/                    # pyiqa NR-IQA [C15], LPIPS [C6], clinical eval, MiO100
├── utils/                         # Visual comparison grids & HTML report card [C7]
├── scripts/                       # Canonical benchmark, training & table scripts
│   ├── run_mairpp_max_v3.py       # Full 1,440 MiO100 evaluator (auto-resumes)
│   ├── train_learned_router.py    # Zero-leakage router trainer
│   ├── eval_desmoke_heldout.py    # Leak-free surgical benchmark (Aug_TEST & TLH_16/17)
│   ├── compute_piqe_fade_desmoke.py # PIQE & FADE* proxy evaluator
│   ├── train_lap_desmoke_gan.py   # Residual DCP-CycleGAN trainer [C18]
│   ├── run_max_v3_ablation.py     # Paired Wilcoxon + Cohen's d ablation
│   └── generate_latex_tables.py   # CSV → booktabs LaTeX table generator
└── results/                       # Verified CSVs, JSONs, reports, grids & guide PPTX
    └── MAIRPP_Complete_Guide_Presentation.pptx
```

---

## 3. Clinical Ethics & Non-Generative Guarantee

- `MAIR++ --profile clinical` uses **`Clinical FDiff+DCP v2`**, which is **100% deterministic, non-generative physics and DSP** — zero neural weights, zero hallucinated anatomy, and 100% offline.
- It is a **research prototype**, **not FDA/CE-cleared** for live intraoperative patient care without IRB approval, blinded surgeon validation, regulatory clearance, and a raw-feed bypass toggle.
- `DCP-CycleGAN (C18)` is retained solely as a generative research comparison baseline in `results/DESMOKE_C18_REPORT.md` and is **not** selected by `--profile clinical`.
