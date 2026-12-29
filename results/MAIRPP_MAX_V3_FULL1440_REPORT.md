# MAIR++-Max v3 (`mairpp_max_v3_full1440`, n=1440) vs Original MAIR & AgenticIR

Generated: 2026-12-29 13:43:56 | **Dual Lowlight (Zero-DCE vs Retinexformer-FiveK)** + **Dual Haze (FDiff+DCP vs MoCE-IR CDD11)** + **Blur-Aware SR**

| Group | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MANIQA ↑ | CLIP-IQA ↑ | MUSIQ ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | AgenticIR *(ICLR 2025, LLM)* | 21.04 | 0.6818 | 0.315 | 0.307 | 0.447 | 56.9 |
| **A** | Original MAIR *(arXiv:2503.09403v2, LLM)* | 21.02 | 0.6715 | 0.296 | 0.333 | 0.475 | 59.2 |
| **A** | **MAIR++-Max v3 *(ours, \$0 API)*** | **20.77** *(Δ-0.25)* | **0.6596** *(Δ-0.0119)* | **0.352** | **0.303** | **0.430** | **55.1** |
| **B** | AgenticIR *(ICLR 2025, LLM)* | 20.55 | 0.7009 | 0.307 | 0.320 | 0.465 | 57.6 |
| **B** | Original MAIR *(arXiv:2503.09403v2, LLM)* | 20.92 | 0.7004 | 0.279 | 0.354 | 0.508 | 61.0 |
| **B** | **MAIR++-Max v3 *(ours, \$0 API)*** | **21.18** *(Δ+0.26)* | **0.7148** *(Δ+0.0144)* | **0.310** | **0.323** | **0.451** | **56.9** |
| **C** | AgenticIR *(ICLR 2025, LLM)* | 18.82 | 0.5474 | 0.449 | 0.270 | 0.395 | 48.7 |
| **C** | Original MAIR *(arXiv:2503.09403v2, LLM)* | 19.42 | 0.5544 | 0.414 | 0.280 | 0.424 | 51.4 |
| **C** | **MAIR++-Max v3 *(ours, \$0 API)*** | **19.17** *(Δ-0.25)* | **0.5550** *(Δ+0.0006)* | **0.482** | **0.245** | **0.329** | **45.6** |

### Per-Combination Breakdown

| G | Combo | PSNR (D→R) | Gain | SSIM | LPIPS ↓ | NIQE ↓ | MANIQA | MUSIQ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A | `dark+noise` | 15.92→18.40 | +2.48 | 0.7099 | 0.253 | 4.33 | 0.396 | 66.0 |
| A | `defocus blur+haze` | 14.58→19.16 | +4.58 | 0.6800 | 0.365 | 6.26 | 0.265 | 51.2 |
| A | `defocus blur+jpeg compression artifact` | 24.36→23.53 | -0.82 | 0.6623 | 0.447 | 7.62 | 0.219 | 40.9 |
| A | `motion blur+dark` | 14.81→16.57 | +1.76 | 0.4901 | 0.321 | 5.21 | 0.249 | 57.3 |
| A | `motion blur+low resolution` | 21.93→21.75 | -0.19 | 0.6292 | 0.387 | 7.19 | 0.249 | 47.6 |
| A | `noise+jpeg compression artifact` | 25.09→25.32 | +0.23 | 0.6629 | 0.393 | 4.48 | 0.336 | 55.0 |
| A | `rain+haze` | 13.24→20.57 | +7.33 | 0.8435 | 0.170 | 4.16 | 0.414 | 68.2 |
| A | `rain+low resolution` | 21.06→20.85 | -0.21 | 0.5986 | 0.480 | 7.41 | 0.298 | 54.3 |
| B | `defocus blur+low resolution` | 24.25→24.19 | -0.06 | 0.7112 | 0.402 | 7.43 | 0.272 | 46.1 |
| B | `haze+noise` | 14.29→20.47 | +6.18 | 0.7824 | 0.195 | 3.90 | 0.396 | 66.9 |
| B | `motion blur+jpeg compression artifact` | 22.24→21.77 | -0.47 | 0.6519 | 0.366 | 6.60 | 0.214 | 46.7 |
| B | `rain+dark` | 16.60→18.28 | +1.68 | 0.7137 | 0.278 | 4.67 | 0.411 | 68.0 |
| C | `dark+defocus blur+jpeg compression artifact` | 15.62→17.66 | +2.04 | 0.5477 | 0.494 | 7.56 | 0.210 | 40.8 |
| C | `haze+motion blur+low resolution` | 14.09→18.07 | +3.98 | 0.5832 | 0.415 | 6.98 | 0.258 | 48.9 |
| C | `motion blur+defocus blur+noise` | 19.13→20.24 | +1.12 | 0.5106 | 0.520 | 6.78 | 0.227 | 39.0 |
| C | `rain+noise+low resolution` | 20.76→20.70 | -0.06 | 0.5786 | 0.499 | 7.47 | 0.285 | 53.8 |
