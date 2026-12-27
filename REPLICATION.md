# MAIR++ (`MAIR+ v2`) — Complete Replication Guide

> **Base Paper:** Jiang et al., *"Multi-Agent Image Restoration"*, `arXiv:2503.09403v2`, *IJCV 2026*  
> **Active Branch:** `phase-2` (milestone commit `8b84af8`)  
> This guide provides exact, verified steps to reproduce every dataset, trained router, benchmark table, statistical ablation, and visual comparison grid reported in [README.md](README.md).

---

## Table of Contents

1. [Hardware & Software Requirements](#1-hardware--software-requirements)
2. [Clone Repository & Pin Caches](#2-clone-repository--pin-caches)
3. [Install Dependencies](#3-install-dependencies)
4. [Datasets & Pretrained Model Weights](#4-datasets--pretrained-model-weights)
5. [Verify Installation](#5-verify-installation)
6. [Reproduce Phase 1 — Detector & Baseline Ablation](#6-reproduce-phase-1--detector--baseline-ablation)
7. [Reproduce Phase 2 — Edge Mode, NR-IQA Gate & Ablation](#7-reproduce-phase-2--edge-mode-nr-iqa-gate--ablation)
8. [Reproduce Phase 3 — Adaptive FDiff+DCP, Full Experts & Learned Router](#8-reproduce-phase-3--adaptive-fdiffdcp-full-experts--learned-router)
9. [Visual Comparison Grids & Single-Image Inference](#9-visual-comparison-grids--single-image-inference)
10. [Expected Output Files & Verified Metrics](#10-expected-output-files--verified-metrics)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Hardware & Software Requirements

| Component | Tested Configuration | Minimum |
| :--- | :--- | :--- |
| **OS** | Windows 11 (PowerShell 5.1) | Windows 10/11 or Linux |
| **GPU** | NVIDIA RTX 3050 Laptop (6 GB VRAM, CUDA) | Optional (`MAIR++-Edge` runs on CPU) |
| **CPU / RAM** | AMD Ryzen 5 7640HS, 15.2 GB RAM | 4-core CPU, 8 GB RAM |
| **Disk Space** | ~25–45 GB on NTFS SSD (recommended) | ~2 GB (Edge/code only) |
| **Python** | 3.13 | 3.10+ |

---

## 2. Clone Repository & Pin Caches

Pinning `TORCH_HOME`, `HF_HOME`, and `PYIQA_CACHE_DIR` keeps all model weights and metric caches inside the repository directory rather than your OS drive.

**Windows PowerShell:**
```powershell
git clone https://github.com/aswinsanthosh2006/MAIR_Project.git F:\Mair
Set-Location F:\Mair
git checkout phase-2

$env:TORCH_HOME="$PWD\models\torch_cache"
$env:HF_HOME="$PWD\models\hf_cache"
$env:PYIQA_CACHE_DIR="$PWD\models\pyiqa_cache"
```

**Linux / macOS:**
```bash
git clone https://github.com/aswinsanthosh2006/MAIR_Project.git
cd MAIR_Project
git checkout phase-2

export TORCH_HOME="$PWD/models/torch_cache"
export HF_HOME="$PWD/models/hf_cache"
export PYIQA_CACHE_DIR="$PWD/models/pyiqa_cache"
```

---

## 3. Install Dependencies

```bash
# Core dependencies (required for all modes)
pip install opencv-python scikit-image numpy scipy einops matplotlib pandas pillow tqdm

# Deep experts, learned router & NR-IQA evaluation suite (Full mode)
pip install torch torchvision timm pyiqa lpips
```

*(For CUDA acceleration on NVIDIA GPUs, install the matching CUDA build of PyTorch from https://pytorch.org/get-started/locally/ before installing `pyiqa`.)*

---

## 4. Datasets & Pretrained Model Weights

Raw datasets and large pretrained checkpoints are **gitignored**. Populate them under `datasets/` and `models/`:

### 4.1 Datasets
1. **Official MiO100 Benchmark** (AgenticIR / MAIR release: 100 HQ images, 1,440 test images across Groups A/B/C, plus 160-image `train_split`):
   ```bash
   python datasets/download_mio100.py
   ```
   Expected layout: `datasets/MiO100/{001.png..100.png, Group A/, Group B/, Group C/, train_split/}`.
2. **Deterministic Clean Academic Benchmarks** (`seed=42`, `manifest.json`):
   ```bash
   python datasets/build_clean_benchmarks.py
   ```
   Generates: `BSD68_s25`, `BSD68_s30`, `Set14_s25`, `Set14_x2`, `Kodak24_s25`, `Kodak24_q10`, `Kodak24_q20`, `JPEG29_proxy_q10`, `JPEG29_proxy_q20` under `datasets/clean_benchmarks/`.
3. **Dehazing & Desmoking Sets:** `datasets/RESIDE/` (Indoor/Outdoor pairs) and `datasets/DeSmoke-LAP dataset/` (real surgical frames).

### 4.2 Pretrained Weights (`models/`)

| Model | Directory | File(s) |
| :--- | :--- | :--- |
| **SwinIR-M Real-SR ×4 (PSNR)** | `models/SwinIR/experiments/pretrained_models/` | `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_PSNR.pth` |
| **SwinIR-M JPEG-CAR** | `models/SwinIR/experiments/pretrained_models/` | `006_CAR_DFWB_s126w7_SwinIR-M_jpeg10.pth` |
| **Restormer Motion Deblur** | `models/Restormer/Motion_Deblurring/pretrained_models/` | `motion_deblurring.pth` |
| **Restormer Defocus Deblur** | `models/phase3_weights/` | `single_image_defocus_deblurring.pth` |
| **Restormer Deraining** | `models/phase3_weights/` | `deraining.pth` |
| **Restormer Blind Color Denoise** | `models/phase3_weights/` | `gaussian_color_denoising_blind.pth` |
| **FBCNN Blind Color JPEG** | `models/phase3_weights/` | `fbcnn_color.pth`, `network_fbcnn.py`, `basicblock.py` *(from `cszn/KAIR`)* |
| **Zero-DCE Low-Light CNN** | `models/phase3_weights/` | `zerodce_epoch99.pth`, `zerodce_model.py` |
| **Learned Router (MobileNetV3)** | `models/learned_router/` | `router_mobilenetv3.pth` *(trained in Step 8.2 below)* |

> `pyiqa` automatically downloads `LPIPS`, `DISTS`, `MANIQA`, `MUSIQ`, `CLIP-IQA`, and `NIQE` weights into `PYIQA_CACHE_DIR` on first use.

---

## 5. Verify Installation

```bash
python test_thresholds.py
python -c "import torch, cv2, pyiqa, timm; print('CUDA:', torch.cuda.is_available())"
```

---

## 6. Reproduce Phase 1 — Detector & Baseline Ablation

```bash
python generate_paper_metrics.py
python run_ablation.py
```
Verifies fixed 4-orientation anisotropic rain detection (`blur: 96.3%`, `noise: 95.0%`, `lowlight: 72.2%`, `haze: 100.0%`) in `results/detector_confusion_matrix_pct.csv` and explicit C2/C4 ablation flags in `results/ablation_summary.csv`.

---

## 7. Reproduce Phase 2 — Edge Mode, NR-IQA Gate & Ablation

```bash
python scripts/run_phase2_suite.py
```
Runs:
- Clean academic benchmarks (`gate_mode="nriqa"` vs `"reference"`) → `results/phase2_clean_benchmarks_summary.csv`
- Stratified MiO100 component ablation (`n=48`, Wilcoxon signed-rank tests) → `results/phase2_mio100_ablation_summary.csv`
- Official MiO100 `MAIR++-Edge` evaluation (`n=320`, 20/combo) → `results/PHASE2_REPORT.md`

---

## 8. Reproduce Phase 3 — Adaptive FDiff+DCP, Full Experts & Learned Router

### 8.1 Adaptive FDiff + DCP Fusion Ablation, Clean Full & Heuristic MiO100
```bash
python scripts/run_phase3_suite.py
```
Outputs: `results/phase3_fdiff_ablation.csv`, `results/phase3_clean_full_summary.csv`, `results/PHASE3_REPORT.md`.

### 8.2 Train Zero-LLM MobileNetV3-Small + Physics Router
Strictly trained on disjoint clean datasets + official MiO100 `train_split` (zero test overlap):
```bash
python scripts/train_learned_router.py
```
Saves `models/learned_router/router_mobilenetv3.pth` and `results/learned_router_metrics.json` (expected validation **Macro-F1 ≈ `0.9100`**).

### 8.3 Evaluate Learned Router v2 on Official MiO100 (Auto-Resumes)
```bash
# Stratified benchmark matching reported tables (n=320, 20/combo)
python scripts/run_phase3_router_eval.py --max-per-combo 20 --router-threshold 0.45

# Full official MiO100 scale-up (all 1,440 test images)
python scripts/run_phase3_router_eval.py --max-per-combo 0 --router-threshold 0.45
```
Outputs: `results/mio100_phase3_router_v2_{per_image,by_combo,by_group}.csv`, `results/mio100_phase3_router_v2_summary.json`, and `results/PHASE3_ROUTER_V2_REPORT.md`.

---

## 9. Visual Comparison Grids & Single-Image Inference

```bash
# 6-row MiO100 grid: Input (Degraded) | MAIR++ Output | Ground Truth
python scripts/visualize_grid.py --show

# Custom folder (e.g., real DeSmoke-LAP surgical frames)
python scripts/visualize_grid.py --input-dir "datasets/DeSmoke-LAP dataset/smoke" --num 6 --out results/visual_grids/desmoke_grid.png --show

# Single image with HTML explainability report card (C7)
python run_pipeline.py --input path/to/image.png --report html
```

---

## 10. Expected Output Files & Verified Metrics

| Artifact | Verified Reference Result |
| :--- | :--- |
| `results/detector_confusion_matrix_pct.csv` | `blur` 96.3%, `noise` 95.0%, `lowlight` 72.2%, `haze` 100.0% |
| `results/phase2_mio100_ablation_summary.csv` | `nriqa` `+0.56 dB` vs `ref` `−0.12 dB` (`p=0.0011`); `-C4` `+0.26 dB` (`p=0.0099`) |
| `results/phase3_fdiff_ablation.csv` | `RESIDE_indoor` `+6.18 dB`, `RESIDE_outdoor` `+6.21 dB` |
| `results/phase3_clean_full_summary.csv` | `BSD68_s25` `+7.42`, `BSD68_s30` `+7.96`, `Set14_s25` `+7.74`, `Kodak24_s25` `+8.93` |
| `results/learned_router_metrics.json` | Validation Macro-F1 `0.9100` |
| `results/PHASE3_ROUTER_V2_REPORT.md` | Group A `20.53 / 0.6598 (6.32s)`, Group B `20.86 / 0.7131 (7.99s)`, Group C `18.94 / 0.5455 (11.30s)` |

---

## 11. Troubleshooting

- **`cv2` / `pyiqa` / `timm` missing:** Run the `pip install` command from Section 3 inside the active Python environment.
- **Large downloads hitting system drive (`C:`):** Verify `TORCH_HOME`, `HF_HOME`, and `PYIQA_CACHE_DIR` are exported in the current terminal *before* launching Python.
- **`basicblock.py` missing for FBCNN:** Copy `models/basicblock.py` from the official `cszn/KAIR` repository into `models/phase3_weights/`.
- **Interrupted long evaluation:** Re-run `scripts/run_phase3_router_eval.py` with the same flags — it automatically resumes from `results/mio100_phase3_router_v2_per_image.csv`.
- **VRAM limits (<6 GB) or CPU-only machine:** Switch to `--profile edge` (or omit GPU deep experts); all classical experts and `Adaptive FDiff + DCP` run strictly on CPU.
- **Note on `JPEG29_proxy`:** Because legacy `LIVE1_subset` files on disk were verified to be AWGN rather than JPEG, `build_clean_benchmarks.py` generates deterministic `Kodak24_q10/q20` and `JPEG29_proxy_q10/q20` JPEG compression sets for clean reproducibility.
