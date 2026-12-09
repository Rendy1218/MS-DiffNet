# MS-DiffNet: Multi-Source Difference-Space Connectome Adaptation for Cross-Site Depression Classification

Official code repository for:

> **Multi-source adaptation for cross-site depression classification via scanner-shift orthogonalization and within-site difference alignment**  
> Deyi Ren, Xingsen Guo, and Zi-gang Huang (*Biology*, MDPI, 2026)

<p align="center">
  <img src="assets/framework.svg" alt="MS-DiffNet Framework Overview" width="100%"/>
</p>

## Overview

**MS-DiffNet** is a strictly convex multi-source difference-space connectome adaptation framework for cross-site resting-state fMRI (rs-fMRI) classification of Major Depressive Disorder (MDD). Operating directly on four whole-brain parcellations (**AAL-116**, **CC200**, **Harvard–Oxford-112**, **Dosenbach-160**) under complementary Euclidean (**Fisher-$z$**) and Riemannian SPD (**log-Euclidean**, $\log(0.9R + 0.1I)$) geometries (**8 views**), MS-DiffNet combines:

1. **Multi-Source Pure Scanner-Shift Subspace Orthogonalization (`ScannerOrth`)**: estimates prevalence-invariant class-balanced site offsets $\hat{s}_k^{(v)} = \frac{1}{2}(\mu_{k,\mathrm{MDD}}^{(v)} + \mu_{k,\mathrm{HC}}^{(v)}) - \bar{m}^{(v)}$ across source hospitals and constrains diagnostic weights $w^{(v)} \perp \hat{s}_k^{(v)}$ under $\sqrt{n_k}$ site weighting.
2. **Three-Stage Within-Site Difference Learning & Adaptive Target Alignment**:
   - **Stage 1 (`AdaptDiffCORAL`)**: within-site RMS gain normalization + sample-size-adaptive low-rank difference covariance alignment ($\tau_k = n_k / (n_k + n_0)$, $n_0 = 40, \gamma = 0.6$).
   - **Stage 2 (`PairDiff`)**: offset-free within-site pairwise difference convex objective cancelling additive site shifts $\mu_k$ and class-prevalence skew $\pi_k$ with **zero random-seed variance**.
   - **Stage 3 (`CondMid`)**: damped class-balanced target midpoint calibration with equal-weight 8-view probability fusion and a **graceful single-subject online fallback ($n_t = 1$, zero target pool, no retraining)**.
3. **Exact Closed-Form Anatomical Attribution**: linear back-projection from dual-SVD weights to ROI–ROI connectivity edges across all 4 atlases × 2 geometries without gradient approximation.

## Key Benchmark Results (Strict 120-Pair Nested LOSO, 16 REST-meta-MDD Sites, $N = 1{,}563$)

*Site S04 permanently excluded from both training and evaluation; all 18 methods use the identical 8-view dual-geometry connectome representation; zero outer target labels used in hyperparameter/epoch selection.*

| Setting / Method | Macro ACC | Macro AUC | Macro BA | Pooled ACC | Pooled AUC | Pooled BA |
|---|---:|---:|---:|---:|---:|---:|
| Fixed GMVE (nested $C$) | 66.46% | 73.56% | 66.72% | 65.83% | 70.98% | 65.62% |
| Shared ERM (10 seeds) | 66.79 ± 0.41% | 73.12 ± 0.47% | 66.99 ± 0.44% | 65.94 ± 0.37% | 69.48 ± 0.21% | 65.80 ± 0.37% |
| ComBat (unsup., 10 seeds) | 66.97 ± 0.51% | 73.12 ± 0.40% | 67.17 ± 0.54% | 66.22 ± 0.30% | 71.18 ± 0.31% | 66.17 ± 0.30% |
| JAN (10 seeds) | 67.30 ± 1.04% | 72.80 ± 0.85% | 67.55 ± 1.04% | 66.28 ± 0.60% | 70.11 ± 0.43% | 66.21 ± 0.59% |
| UFA-Net (10 seeds) | 66.83 ± 1.04% | 72.45 ± 0.59% | 67.06 ± 1.00% | 66.08 ± 0.58% | 70.17 ± 0.36% | 66.01 ± 0.56% |
| **MS-DiffNet — Online ($n_t = 1$, zero target data)** | 67.59% | 74.16% | 67.77% | 66.47% | 71.59% | 66.33% |
| **MS-DiffNet — Full (ours, zero seed variance)** | **68.03%** | **74.60%** | **68.18%** | **67.50%** | **72.40%** | **67.46%** |

- Ranks **#1 on all 6 metrics** and significantly outperforms **all 17/17 comparators** ($p \le 0.0182$, exact paired Wilcoxon & DeLong tests).
- Reduces cross-site energy distance in **16/16 unseen hospitals** ($-48.3\%$ overall, $p < 10^{-4}$).
- Generalizes to **first-episode drug-naive MDD** ($n = 225$: **74.44% Macro AUC**), tracks **HAMD-17** ($\rho = +0.129, p = 0.0005$) and **HAMA** ($\rho = +0.125, p = 0.0041$), and is invariant to medication ($p = 0.143$) and recurrence ($p = 0.991$).
- Default-mode network anchors **27.20%** of attribution; **14/16** leading connections retain descriptive BH-FDR $q < 0.05$ after adjusting for age, sex, mean FD, and education (led by `CC144 (DMN) – CC168 (FPN)` weaker in MDD across **16/16 sites**).

## Quick Start (Standalone Verification)

```bash
pip install -r requirements.txt
python -m msdiffnet.model
```

## Repository Structure

```text
MS-DiffNet/
├── msdiffnet/
│   └── model.py                             # Standalone MS-DiffNet module (AdaptDiffCORAL + ScannerOrth + PairDiff + CondMid + Online mode)
├── scripts/
│   ├── 01_build_roi_to_network.py           # Schaefer-100 / Yeo-7 ROI-to-network mapping
│   ├── 02_prepare_raw_connectomes.py        # 4-atlas dual-geometry extraction & waveform-similarity audit
│   ├── 03_build_nested_svd_cache.py         # Strict 120-pair nested LOSO source-only SVD caches
│   ├── 04_run_msdiffnet_nested_loso.py      # Formal nested LOSO evaluation for MS-DiffNet & Fixed GMVE
│   ├── 05_run_18method_benchmark.py         # Unified-input 18-method benchmark (10 formal seeds + Wilcoxon & DeLong)
│   ├── 06_run_ablations_and_posthoc.py      # Capacity-matched ablations, all-16-site energy distance, covariate meta-OLS (+Education), deduplication
│   ├── 07_run_clinical_and_deployment.py    # Clinical subgroups (FEDN/HAMD/HAMA/meds), input synergy, online n_t=1 deployment
│   ├── 08_run_interpretability_and_figures.py # Exact closed-form edge/ROI attribution + editorial figures
│   ├── 09_render_bonus_figures.py           # Pareto landscape, clinical validation & 14-edge glass-brain connectome figures
│   ├── 10_render_framework_svg.py           # Vector SVG -> PDF framework schematic generator
│   └── 11_generate_latex_tables.py          # Automated LaTeX table generator from aggregate summary JSONs
├── results/                                 # Non-identifiable aggregate summary JSONs (zero participant-level data)
├── assets/
│   └── framework.svg                        # Vector architecture schematic
├── requirements.txt
└── LICENSE
```

## Data Availability

This repository contains **only code and non-identifiable aggregate summary statistics**—no participant-level REST-meta-MDD data are redistributed. Access to REST-meta-MDD imaging derivatives and phenotypic tables can be requested directly from the consortium at [http://rfmri.org/REST-meta-MDD](http://rfmri.org/REST-meta-MDD). Update the data root paths at the top of `scripts/01_*.py`–`09_*.py` to point to your local REST-meta-MDD directory before executing the full pipeline.

## License

Released under the [MIT License](LICENSE).
