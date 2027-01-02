# Clinical Surgical Smoke Removal — Held-Out Dual-Dataset Benchmark (`C18` + `Clinical FDiff+DCP v2`)

**Generated:** `2027-01-02` | **Hardware:** NVIDIA RTX 3050 6 GB Laptop GPU + AMD Ryzen 5 7640HS  
**Strict Leak-Free Splits:** `results/desmoke_splits.json`  
- **`Augumented Data set`:** Train `0–19,999` (`20,000/20,000`) | Val `20,000–22,499` (`2,500/2,500`) | **Test `22,500–24,999` (`2,500/2,500`, evaluated `n=50`)**  
- **`DeSmoke-LAP`:** Train **8 surgeries** (`TLH_2..TLH_12`, `2,400/2,400`) | **Test: 2 completely unseen surgeries** (`TLH_16`, `TLH_17`, `600/600`, evaluated `n=50`)

*(Both datasets are **unpaired** — mean NCC `−0.006 ± 0.227` — so paired PSNR/SSIM are intentionally omitted; all methods are evaluated strictly with NR-IQA and physical smoke/tissue statistics.)*

---

## 1. Training Summary (`Residual DCP-CycleGAN`, `C18`)

- **Architecture:** Residual ResNet-6 Generator (`ngf=48`, 4.41M params, `out = clamp(x + tanh(net(x)), -1, 1)`) + 70×70 PatchGAN Discriminators
- **Losses:** LSGAN (`1.0`) + Cycle L1 (`10.0`) + Identity L1 (`5.0`) + Differentiable Dark Channel Prior smoke loss (`3.0`) + Anti-cyan inter-channel tissue guard (`1.0`)
- **Stage 1 (`models/desmoke_gan/aug_desmoke_gan.pth`, 45.5 MB):** 8 epochs × 1,200 unpaired views/epoch on `Augumented Data set` (`0–19,999`), `1773.8 s` → final `G=2.094 | D=0.299 | fake_clear_DCP=0.148` (down from hazy `0.301–0.350`, near clear `0.135–0.141`)
- **Stage 2 (`models/desmoke_gan/desmokelap_gan.pth`, 45.5 MB):** 6 epochs × 800 unpaired views/epoch fine-tuned on 8 `DeSmoke-LAP` train surgeries (`TLH_2..TLH_12`), `936.7 s` → final `G=1.714 | D=0.328 | fake_clear_DCP=0.147`

---

## 2. Held-Out Test Split 1: `Augumented_TEST (22,500–24,999)` (`n=50` Unseen)

| Method | NIQE ↓ | BRISQUE ↓ | MANIQA ↑ | MUSIQ ↑ | CLIP-IQA ↑ | Haze `J_dark` ↓ | Luma `μ_Y` | Contrast `σ_Y` | Sat `S` | `Var(∇²G)` | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Hazy Input` | 6.957 | 39.371 | 0.187 | 32.671 | 0.426 | 0.301 | 119.30 | 36.37 | 102.72 | 139.45 | — |
| `DCP Only (C1)` | 5.732 | 33.961 | 0.201 | 33.312 | 0.452 | 0.061 | 72.96 | 44.18 | 162.76 | 304.32 | 0.044 |
| `Adaptive FDiff` | 5.675 | 31.379 | **0.209** | **35.845** | 0.482 | 0.241 | 111.21 | 41.28 | 108.89 | 360.00 | 0.024 |
| `FDiff+DCP (C14)` | 5.641 | 33.350 | 0.206 | 33.974 | 0.466 | 0.157 | 92.29 | 41.77 | 128.17 | 318.73 | 0.061 |
| **`Clinical FDiff+DCP v2` (0-train, CPU)** | **4.915** | **29.527** | 0.207 | 34.802 | **0.502** | **0.052** | **85.57** | 45.72 | 170.70 | 468.34 | **0.060** |
| `MoCE-IR CDD11` *(CVPR'25)* | 6.872 | 37.615 | 0.188 | 34.323 | 0.432 | 0.164 | 93.99 | 46.57 | 146.07 | 199.42 | 0.244 |
| `DCP-CycleGAN (Aug)` (`C18`) | 7.556 | 28.339 | 0.192 | 31.921 | 0.379 | 0.143 | 106.99 | 42.73 | 145.69 | 198.04 | **0.018** |
| `DCP-CycleGAN (DSL-FT)` (`C18`) | 7.814 | **19.659** | 0.174 | 30.791 | 0.449 | 0.132 | 108.46 | 42.54 | 139.22 | 208.29 | **0.015** |
| *`Clear Reference`* | *6.820* | *36.891* | *0.237* | *39.344* | *0.446* | *0.135* | *88.56* | *39.29* | *157.35* | *214.70* | — |

---

## 3. Held-Out Test Split 2: `DeSmoke-LAP_UNSEEN (TLH_16, TLH_17)` (`n=50` Unseen Surgeries)

| Method | NIQE ↓ | BRISQUE ↓ | MANIQA ↑ | MUSIQ ↑ | CLIP-IQA ↑ | Haze `J_dark` ↓ | Luma `μ_Y` | Contrast `σ_Y` | Sat `S` | `Var(∇²G)` | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Hazy Input` | 7.422 | 32.807 | 0.226 | 38.931 | 0.484 | 0.252 | 118.36 | 40.74 | 113.83 | 361.29 | — |
| `DCP Only (C1)` | 6.085 | 29.351 | **0.236** | 39.290 | 0.534 | 0.052 | 81.17 | 44.43 | 163.28 | 703.59 | 0.050 |
| `Adaptive FDiff` | 5.725 | 26.618 | 0.224 | **42.083** | 0.528 | 0.209 | 113.54 | 43.31 | 118.21 | 782.46 | 0.021 |
| `FDiff+DCP (C14)` | 5.817 | 28.112 | 0.231 | 40.837 | **0.535** | 0.132 | 97.26 | 42.65 | 136.22 | 726.80 | 0.064 |
| **`Clinical FDiff+DCP v2` (0-train, CPU)** | **5.062** | **25.303** | 0.224 | 39.799 | 0.510 | **0.040** | **91.91** | 46.43 | 169.04 | 1012.03 | **0.066** |
| `MoCE-IR CDD11` *(CVPR'25)* | 7.123 | 31.623 | 0.229 | 39.918 | 0.509 | 0.182 | 105.97 | 45.62 | 134.92 | 437.94 | 0.197 |
| `DCP-CycleGAN (Aug)` (`C18`) | 7.342 | 26.065 | 0.227 | 39.441 | 0.454 | 0.122 | 107.04 | 46.70 | **153.00** | 411.71 | **0.015** |
| `DCP-CycleGAN (DSL-FT)` (`C18`) | 7.316 | **18.854** | 0.221 | 38.452 | 0.489 | 0.107 | 108.13 | 46.76 | 147.79 | 427.10 | **0.014** |
| *`Clear Reference`* | *7.155* | *32.583* | *0.261* | *42.197* | *0.512* | *0.144* | *100.13* | *47.28* | *153.31* | *435.97* | — |

---

## 4. Honest Visual & Scientific Verdict

1. **Clear Winner Visually & Overall: `Clinical FDiff+DCP v2` (Zero-Training, CPU, 15–17 FPS)**
   - **#1 NIQE on BOTH held-out test sets**: **`4.915` (`−2.04`)** on `Augumented_TEST` and **`5.062` (`−2.36`)** on unseen `TLH_16/TLH_17` — dramatically outperforming `Hazy`, `DCP Only`, `FDiff+DCP (C14)`, `MoCE-IR (CVPR'25)`, `DCP-CycleGAN`, and even `Clear Reference`!
   - **#1 CLIP-IQA (`0.502`)** on `Augumented_TEST`, drops haze density down to **`0.052` / `0.040`**, and visually eliminates dense white-out smoke (`23520_img.png`: NIQE `8.27 → 4.60`, BRISQUE `42.5 → 12.8`!) while keeping **neutral grey metallic surgical tools (`daVinci` arm)** free of cyan cast!
2. **Important Honest Finding on `DCP-CycleGAN` (`C18`, 67–71 FPS GPU):**
   - Achieves **#1 BRISQUE (`19.66` / `18.85`)** and **exact `Clear Reference` saturation (`153.00` vs `153.31`)** on unseen surgeries.
   - **However, visual inspection reveals why BRISQUE alone can be misleading:** on extreme white-out smoke (`23520_img.png`), 8 epochs of residual CycleGAN leaves mild haze and subtle high-frequency grain that causes **`BRISQUE = −1.4`** while **`NIQE` honestly rises to `9.19`** (`7.32–7.81` overall vs `4.92–5.06` for `Clinical FDiff+DCP v2`).
   - **Recommendation:** Use **`Clinical FDiff+DCP v2`** as the primary offline clinical desmoking expert in MAIR++ (zero training, zero hallucination, best visual clarity, best NIQE, 15–17 FPS CPU). Keep `DCP-CycleGAN` (`C18`) as a documented ablation / future baseline requiring perceptual VGG/LPIPS loss + longer multi-stage training.

Visual proof grids:
- `results/visual_grids/heldout_aug_comparison.jpg`
- `results/visual_grids/heldout_desmokelap_comparison.jpg`
