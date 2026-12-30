MAIR++ Journal Manuscript — Overleaf Upload Package
===================================================

How to Compile in Overleaf
--------------------------
1. Go to Overleaf -> New Project -> Upload Project.
2. Upload `MAIRPP_Overleaf_Package.zip` directly (do NOT extract first).
3. Verify Menu -> Compiler is set to `pdfLaTeX` and Main document is `main.tex`.
4. Click Recompile.

Package Contents
----------------
- `main.tex`       : Complete self-contained journal manuscript (9 sections,
                     Algorithm 1, 17 inline tables, 10 figures, 31 verified refs).
- `figures/`       :
    * `fig1_architecture.pdf`              (Vector dual-profile architecture diagram)
    * `fig2_mio100_qualitative.jpg`        (Real Official MiO100 A/B/C visual grid)
    * `fig3_mio100_comparison.pdf`         (Official MiO100 PSNR & SSIM bar chart)
    * `fig4_mio100_combos.pdf`             (16-combo diverging ΔPSNR chart, n=1,440)
    * `fig5_dehaze_desmoke_qualitative.jpg`(RESIDE Indoor/Outdoor + DeSmoke-LAP grid)
    * `fig6_perception_diagnostics.pdf`    (Confusion matrix + MobileNetV3 router F1)
    * `fig7_ablation_efficiency.pdf`       (Phase 2 ablation + PSNR vs latency Pareto)
    * `fig8_expert_arbitration.pdf`        (Dual-expert arbitration & usage, n=1,440)
    * `fig9_clean_and_smoke.pdf`           (Clean denoising + smoke intensity sweep)
    * `fig10_clean_denoise_qualitative.jpg`(BSD68 / Set14 / Kodak24 Edge vs Full strip)

Author Metadata & Verification
------------------------------
- Authors, affiliations, emails, and corresponding author match `mair_agentic_rejiram.pdf`.
- All metrics trace directly to verified artifacts in:
  https://github.com/aswinsanthosh2006/MAIR_Project (branch `phase-2`, commit `c081938`).
- All equations match exact repository source code (`core/degradation_detector.py`,
  `experts/adaptive_fdiff_expert.py`, `experts/wiener_deblur_expert.py`,
  `core/learned_router.py`, `scripts/run_mairpp_max_v3.py`).
