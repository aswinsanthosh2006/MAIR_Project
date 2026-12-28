# MAIR++-Max v3 (`mairpp_max_v3`, n=320) vs Original MAIR & AgenticIR

Generated: 2026-12-28 11:46:41 | **Dual Lowlight (Zero-DCE vs Retinexformer-FiveK)** + **Dual Haze (FDiff+DCP vs MoCE-IR CDD11)** + **Blur-Aware SR**

| Group | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MANIQA ↑ | CLIP-IQA ↑ | MUSIQ ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | AgenticIR *(ICLR 2025, LLM)* | 21.04 | 0.6818 | 0.315 | 0.307 | 0.447 | 56.9 |
| **A** | Original MAIR *(arXiv:2503.09403v2, LLM)* | 21.02 | 0.6715 | 0.296 | 0.333 | 0.475 | 59.2 |
| **A** | **MAIR++-Max v3 *(ours, \$0 API)*** | **21.02** *(Δ+0.00)* | **0.6656** *(Δ-0.0059)* | **0.337** | **0.311** | **0.468** | **56.1** |
| **B** | AgenticIR *(ICLR 2025, LLM)* | 20.55 | 0.7009 | 0.307 | 0.320 | 0.465 | 57.6 |
| **B** | Original MAIR *(arXiv:2503.09403v2, LLM)* | 20.92 | 0.7004 | 0.279 | 0.354 | 0.508 | 61.0 |
| **B** | **MAIR++-Max v3 *(ours, \$0 API)*** | **21.59** *(Δ+0.67)* | **0.7229** *(Δ+0.0225)* | **0.289** | **0.352** | **0.514** | **60.3** |
| **C** | AgenticIR *(ICLR 2025, LLM)* | 18.82 | 0.5474 | 0.449 | 0.270 | 0.395 | 48.7 |
| **C** | Original MAIR *(arXiv:2503.09403v2, LLM)* | 19.42 | 0.5544 | 0.414 | 0.280 | 0.424 | 51.4 |
| **C** | **MAIR++-Max v3 *(ours, \$0 API)*** | **19.19** *(Δ-0.23)* | **0.5505** *(Δ-0.0039)* | **0.464** | **0.259** | **0.366** | **49.4** |

### Per-Combination Breakdown

| G | Combo | PSNR (D→R) | Gain | SSIM | LPIPS ↓ | NIQE ↓ | MANIQA | MUSIQ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A | `dark+noise` | 15.96→19.43 | +3.47 | 0.7396 | 0.222 | 3.80 | 0.403 | 67.2 |
| A | `defocus blur+haze` | 15.80→18.99 | +3.18 | 0.6643 | 0.380 | 6.29 | 0.257 | 50.6 |
| A | `defocus blur+jpeg compression artifact` | 23.47→23.62 | +0.15 | 0.6323 | 0.468 | 7.92 | 0.223 | 39.9 |
| A | `motion blur+dark` | 13.78→16.65 | +2.87 | 0.5190 | 0.322 | 5.37 | 0.252 | 59.0 |
| A | `motion blur+low resolution` | 21.12→21.57 | +0.45 | 0.6005 | 0.397 | 7.17 | 0.269 | 51.2 |
| A | `noise+jpeg compression artifact` | 24.58→25.58 | +1.00 | 0.6968 | 0.327 | 4.37 | 0.359 | 57.5 |
| A | `rain+haze` | 14.44→21.83 | +7.40 | 0.8802 | 0.114 | 3.61 | 0.421 | 69.7 |
| A | `rain+low resolution` | 20.50→20.51 | +0.01 | 0.5923 | 0.463 | 6.99 | 0.303 | 53.4 |
| B | `defocus blur+low resolution` | 23.61→24.54 | +0.94 | 0.7115 | 0.388 | 7.31 | 0.303 | 49.1 |
| B | `haze+noise` | 14.56→20.36 | +5.80 | 0.7908 | 0.183 | 3.67 | 0.433 | 70.4 |
| B | `motion blur+jpeg compression artifact` | 21.69→22.10 | +0.41 | 0.6526 | 0.342 | 6.27 | 0.238 | 52.6 |
| B | `rain+dark` | 16.69→19.35 | +2.67 | 0.7368 | 0.244 | 4.70 | 0.434 | 69.1 |
| C | `dark+defocus blur+jpeg compression artifact` | 14.66→17.69 | +3.03 | 0.5488 | 0.490 | 7.56 | 0.223 | 43.7 |
| C | `haze+motion blur+low resolution` | 14.41→17.84 | +3.43 | 0.5770 | 0.390 | 6.87 | 0.287 | 54.7 |
| C | `motion blur+defocus blur+noise` | 18.52→20.71 | +2.18 | 0.4995 | 0.499 | 6.62 | 0.238 | 44.0 |
| C | `rain+noise+low resolution` | 20.19→20.52 | +0.32 | 0.5765 | 0.476 | 7.41 | 0.289 | 55.0 |
