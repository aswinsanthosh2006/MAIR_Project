# Tier 1 Isolated Gating & Threshold Ablation (vs Saved Router v2)

Generated: 2026-12-27 11:15:40 | Combos: 5 × 12 = 60 images | Total time: 5802.1s

## Overall Summary (5 Target Combos)

| Variant | n | PSNR (D→R) | Gain | SSIM | LPIPS ↓ | MUSIQ ↑ | Rollbacks | Time (s/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Router_v2` | 60 | 19.99→21.17 | +1.18 | 0.7016 | 0.308 | 59.7 | 2 | 8.45 |
| `T1_alpha` | 60 | 19.99→21.26 | +1.27 | 0.7025 | 0.305 | 59.7 | 4 | 34.99 |
| `T1_cal` | 60 | 19.99→21.55 | +1.56 | 0.7135 | 0.293 | 60.2 | 5 | 38.59 |
| `T1_ens` | 60 | 19.99→21.26 | +1.28 | 0.7040 | 0.306 | 59.8 | 13 | 21.66 |

## Per-Combo Breakdown

| G | Combo | Variant | PSNR | Gain | SSIM | LPIPS ↓ | MUSIQ ↑ | Rollbacks |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| A | `defocus blur+jpeg compression artifact` | `Router_v2` | 23.50 | -0.90 | 0.6455 | 0.434 | 45.0 | 0 |
| A | `defocus blur+jpeg compression artifact` | `T1_alpha` | 23.80 | -0.60 | 0.6514 | 0.434 | 45.3 | 1 |
| A | `defocus blur+jpeg compression artifact` | `T1_cal` | 23.85 | -0.55 | 0.6528 | 0.432 | 45.5 | 2 |
| A | `defocus blur+jpeg compression artifact` | `T1_ens` | 23.50 | -0.90 | 0.6455 | 0.434 | 45.0 | 2 |
| A | `motion blur+low resolution` | `Router_v2` | 21.04 | -0.90 | 0.5696 | 0.368 | 57.0 | 0 |
| A | `motion blur+low resolution` | `T1_alpha` | 21.04 | -0.90 | 0.5696 | 0.368 | 57.1 | 2 |
| A | `motion blur+low resolution` | `T1_cal` | 21.04 | -0.90 | 0.5696 | 0.368 | 57.0 | 2 |
| A | `motion blur+low resolution` | `T1_ens` | 21.04 | -0.90 | 0.5696 | 0.368 | 57.0 | 3 |
| A | `rain+haze` | `Router_v2` | 19.26 | +4.44 | 0.8485 | 0.143 | 71.5 | 0 |
| A | `rain+haze` | `T1_alpha` | 19.10 | +4.28 | 0.8464 | 0.144 | 71.7 | 1 |
| A | `rain+haze` | `T1_cal` | 19.10 | +4.28 | 0.8464 | 0.144 | 71.7 | 1 |
| A | `rain+haze` | `T1_ens` | 18.99 | +4.17 | 0.8450 | 0.146 | 71.7 | 2 |
| B | `haze+noise` | `Router_v2` | 18.63 | +3.56 | 0.7326 | 0.269 | 68.5 | 0 |
| B | `haze+noise` | `T1_alpha` | 18.63 | +3.56 | 0.7326 | 0.269 | 68.5 | 0 |
| B | `haze+noise` | `T1_cal` | 20.05 | +4.97 | 0.7863 | 0.209 | 71.0 | 0 |
| B | `haze+noise` | `T1_ens` | 18.63 | +3.56 | 0.7326 | 0.269 | 68.5 | 0 |
| B | `motion blur+jpeg compression artifact` | `Router_v2` | 23.40 | -0.30 | 0.7119 | 0.329 | 56.5 | 2 |
| B | `motion blur+jpeg compression artifact` | `T1_alpha` | 23.72 | +0.02 | 0.7125 | 0.311 | 55.7 | 0 |
| B | `motion blur+jpeg compression artifact` | `T1_cal` | 23.72 | +0.02 | 0.7125 | 0.311 | 55.7 | 0 |
| B | `motion blur+jpeg compression artifact` | `T1_ens` | 24.16 | +0.46 | 0.7273 | 0.315 | 56.9 | 6 |
