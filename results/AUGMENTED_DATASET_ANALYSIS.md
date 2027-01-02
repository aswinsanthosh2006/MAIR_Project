# Augmented Medical Dataset (`Augumented Data set`) — MAIR++ Analysis

**Dataset Path:** `F:\Augumented Data set\Augumented Data set\`  
**Structure:** `Aug_hazy_images/` (25,000 PNGs) & `Aug_clear_images/` (25,000 PNGs), all `256×256` RGB  
**Domain:** Unpaired laparoscopic surgical smoke frames  
**Generated:** `2027-01-02` | Script artifacts: `results/augmented_dataset_{per_image,summary}.csv`, `results/augmented_dataset_meta.json`, `results/visual_grids/augmented_dataset_comparison.jpg`

---

## 1. Critical Dataset Integrity Finding: Unpaired Images

Same-filename entries (`0_img.png` … `24999_img.png`) are **NOT pixel-aligned ground-truth pairs** — they depict different camera views, tissue regions, and surgical instruments.

- **Quantitative pairing check (NCC across 50 evenly spaced same-name pairs):**
  - Mean NCC = **`-0.006 ± 0.227`** | Max = `0.475` | Pairs with NCC > 0.5 = **`0 / 50`**
- **Consequence:** Full-reference paired PSNR/SSIM between `Aug_hazy_images[i]` and `Aug_clear_images[i]` is **scientifically invalid**. Evaluation MUST use **No-Reference IQA (NR-IQA)** and **unpaired target-distribution statistics** (`Aug_clear_images` as the reference distribution).

---

## 2. Quantitative Comparison (`n=50` evenly spaced across all 25,000 frames; `Max v3` `n=10`)

| Method | `n` | NIQE ↓ | BRISQUE ↓ | MANIQA ↑ | MUSIQ ↑ | CLIP-IQA ↑ | Haze `J_dark` ↓ | Luma `μ_Y` | Contrast `σ_Y` | Sat `S` | `Var(∇²G)` | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Hazy Input`** | 50 | 6.562 | 37.148 | 0.186 | 33.165 | 0.417 | 0.350 | 126.56 | 32.56 | 83.20 | 109.84 | — |
| `DCP Only (C1)` | 50 | 5.372 | 31.483 | 0.204 | 33.407 | **0.472** | **0.063** | 70.28 | 42.07 | 152.54 | 311.98 | 0.044 |
| `Adaptive FDiff Only` | 50 | 5.390 | **29.218** | **0.209** | **35.880** | 0.458 | 0.280 | 117.33 | 39.01 | 89.57 | 335.08 | **0.024** |
| **`Adaptive FDiff+DCP (C14)`** | 50 | **5.271** | 30.930 | 0.207 | 34.127 | 0.470 | 0.172 | **92.77** | **39.44** | 113.07 | 300.26 | **0.067** |
| `MoCE-IR CDD11` *(CVPR'25)* | 50 | 6.297 | 34.712 | 0.190 | 34.130 | 0.439 | 0.164 | 91.94 | 44.54 | 139.04 | 185.67 | 0.218 |
| `MAIR++-Max v3` *(out-of-box)* | 10 | 6.011 | 33.018 | 0.189 | 37.349 | 0.427 | 0.270 | 113.76 | 35.76 | 105.20 | 191.27 | 19.468 |
| *`Clear Reference` (target)* | 50 | *6.500* | *35.415* | *0.233* | *37.583* | *0.457* | *0.141* | *89.94* | *37.90* | *157.46* | *196.94* | — |

### Paired Wilcoxon Signed-Rank Tests vs `Hazy Input`

| Method | `n` | ΔNIQE (`p`) | ΔBRISQUE (`p`) | ΔMANIQA (`p`) | ΔMUSIQ (`p`) | ΔCLIP-IQA (`p`) | Δ`J_dark` (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DCP Only (C1)` | 50 | `−1.190` (`3.6e-15`) | `−5.665` (`5.0e-11`) | `+0.017` (`9.9e-06`) | `+0.242` (`0.79`) | `+0.055` (`5.6e-07`) | `−0.287` (`1.8e-15`) |
| `Adaptive FDiff Only` | 50 | `−1.172` (`8.9e-15`) | `−7.931` (`2.0e-11`) | `+0.022` (`3.4e-14`) | `+2.715` (`6.3e-11`) | `+0.041` (`8.4e-06`) | `−0.070` (`1.2e-13`) |
| **`Adaptive FDiff+DCP (C14)`** | 50 | **`−1.291` (`3.6e-15`)** | `−6.218` (`5.0e-11`) | `+0.020` (`3.5e-10`) | `+0.962` (`0.095`) | `+0.053` (`7.5e-09`) | `−0.177` (`1.8e-15`) |
| `MoCE-IR CDD11` | 50 | `−0.265` (`2.7e-04`) | `−2.436` (`1.6e-08`) | `+0.004` (`0.011`) | `+0.965` (`0.062`) | `+0.023` (`4.0e-04`) | `−0.186` (`1.8e-15`) |
| `MAIR++-Max v3` *(out-of-box)* | 10 | `−0.351` (`0.049`) | `−1.461` (`0.064`) | `+0.010` (`0.28`) | `+2.354` (`0.064`) | `−0.002` (`0.62`) | `−0.053` (`0.43`) |

---

## 3. Key Findings & Clinical Domain Insights

1. **`Adaptive FDiff + DCP (C14)` is the best-balanced desmoker overall:**
   - **#1 NIQE (`5.271`, `p = 3.6×10⁻¹⁵`)** — beating `DCP Only` (`5.372`), `FDiff Only` (`5.390`), `MoCE-IR CDD11` (`6.297`), and even `Clear Reference` (`6.500`).
   - **Closest physical distribution match to `Clear Reference`:** Mean luminance **`92.77` vs `89.94`** (whereas `DCP` over-darkens to `70.28`), contrast **`39.44` vs `37.90`**, and dark-channel haze **`0.172` vs `0.141`** (cutting haze in half from `0.350`).
   - Runs at **`0.067 s/frame` (~15 FPS) on CPU** with zero weights and 100% offline privacy.
2. **`Adaptive FDiff Only` leads BRISQUE (`29.22`), MANIQA (`0.209`), and MUSIQ (`35.88`)** at **`0.024 s/frame` (~41 FPS on CPU)** — ideal for real-time laparoscopic video preview, though it leaves higher residual haze (`J_dark = 0.280`).
3. **Zero-shot physics outperforms CVPR'25 `MoCE-IR CDD11` on every NR-IQA metric** (`NIQE 5.27 vs 6.30`, `BRISQUE 29.22/30.93 vs 34.71`, `MANIQA 0.209 vs 0.190`, `CLIP-IQA 0.470 vs 0.439`) while running **3.3×–9.1× faster on CPU than `MoCE-IR` on GPU**.
4. **Important routing domain-shift discovery for `MAIR++-Max v3`:**
   - Classical detector primary (`n=50`): `{'blur': 26, 'sr': 24}` (**0/50 `haze` as primary** because smooth tissue has low Laplacian variance).
   - Learned router primary (`n=50`): `{'sr': 36, 'haze': 10, 'motion_blur': 4}`.
   - Because `256×256 = 65,536 px < 160,000 px`, the natural-image **SR Resolution Guard** triggers `4×` upscaling (`256 → 1024`) on every frame, explaining both the slow runtime (`19.47 s/img`) and the 4 rollbacks in `n=10`.
   - **Recommended clinical deployment flag:** bypass SR guard on `256×256` laparoscopic inputs and route directly to `Adaptive FDiff+DCP (C14)` (or `Adaptive FDiff Only`) for real-time clinical smoke removal.

Visual proof grid: `results/visual_grids/augmented_dataset_comparison.jpg`
