# Small-Sample Computational Pathology Model Evaluation (`N <= 200`)

**Fixed-Score Inference, Algorithm-Level Uncertainty, and Ranking Instability**

This repository provides the self-contained synthetic simulation modules, aggregate benchmark summary tables, nested cross-validation pipeline code, and one-command verification suite accompanying the methodological manuscript prepared for submission to *BMC Medical Research Methodology* (Research Article).

---

## Scope & Data Availability Boundary (Important)

- **100% Public Formal & Quick Synthetic Code:** All Target A fixed-score binormal simulations (`wp06_ba_formal.py`), Target B crossed train × test resampling and `500 × 100 = 50,000`-combination two-way random-effects ANOVA (`wp06_bb_formal.py`), inner bootstrap budget sensitivity audits (`B = 60, 500, 2,000`; `wp16_05_bootstrap_audit.py`), and exploratory Appendix `Rule A/B/C/D` decision trade-off simulations (`wp10_decision_framework.py`) are fully synthetic and runnable end-to-end with zero restricted clinical data.
- **Restricted Clinical WSI Representations:** Raw patient-level frozen 512-patch representations (`CONCH`, `CTransPath`, `Prov-GigaPath`, `Virchow`) from the institutional gastric cancer surgical resection archive (`N = 196` patients, `198` `.ndpi` WSIs; Ethics Approval No. `EC-LW26-308`, Ethics Committee of The First Affiliated Hospital of Henan Medical University) are governed by institutional data protection policies and are **not publicly redistributed** in this repository. Exact patient-level empirical recalculation of `Table_S2_NestedC_Learning_Curves.csv` requires approved institutional access; the exact nested `5 × 3` CV evaluation pipeline (`simulations/nested_c_learning_curves.py`) and aggregate cohort summary tables are provided publicly.
- **Table S2 Metrics, Seed Schedule, & Stepped Kendall's Tau:** In `Table_S2_NestedC_Learning_Curves.csv`, `Most_Frequent_Top1_Encoder` and `Top1_Selection_Frequency_Pct` summarize split-win stability, whereas `Mean_AUROC_Leader_Encoder`, `Mean_AUROC_RunnerUp_Encoder`, and `Mean_Leader_vs_RunnerUp_Paired_Delta` report the top two encoders ordered by 200-evaluation **mean AUROC** and their mean paired difference (note: in 5 small-subsample rows—`lnm n=75`, `lvi n=50`, and `pni n=50, 75, 100`—the modal split winner differs from `Mean_AUROC_Leader_Encoder`). Pairwise Kendall's `tau` is averaged across `4,060` stepped pairs (`step = max(1, 200 // 40) = 5` out of `19,900` pairs). Exact formal calling pattern for an approved dataset sorted by `patient_id`:
  ```python
  sizes = [n for n in [50, 75, 100, 150] if n < len(y_ep)] + [len(y_ep)]
  for s_i, n_sub in enumerate(sizes):
      row = evaluate_nested_c_learning_curve_cell(
          ep, n_sub, feats_ep, y_ep, encs, n_evals=200, seed=20261123 + 100 * s_i
      )  # Full-cohort N_max (s_i = 4) uses seed 20261523
  ```
- **Contrast Direction Conventions:** Target A synthetic generators and fixed-score simulation tables (`wp06_ba_formal.py`, `simulate_fixed_scores.py`) parameterize `AUC_B = AUC_A - delta` (`Delta_Definition = AUC_A_minus_AUC_B`), whereas Target B crossed resampling / ANOVA (`wp06_bb_formal.py`), the exploratory appendix (`wp10_decision_framework.py`), the synthetic demo (`run_synthetic_repro_demo.py`), and the manuscript equations define `AUC_B - AUC_A` (`AUC_B_minus_AUC_A`). All simulation functions in `simulations/inference_methods.py` explicitly label `contrast_definition` and support `contrast="A_minus_B"` / `"B_minus_A"`.

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── environment_versions.txt
├── REPRODUCIBILITY_MANIFEST.md
├── configs/
│   ├── simulation_config.yaml             # Target A & Target B synthetic grid parameters
│   ├── wp06_c_config.yaml                 # Supplementary Rule A/B/C parameters
│   └── wp10_config.yaml                   # Formal Appendix Rule A/B/C vs Rule D & utility grid
├── reproducibility/
│   ├── run_synthetic_repro_demo.py        # Self-contained 4-module quick synthetic demo (< 15 s)
│   └── synthetic_demo_smoke_output.json   # Verified smoke-test output
├── simulations/
│   ├── fast_logreg.py                     # Deterministic damped Newton-IRLS L2 logistic solver
│   ├── inference_methods.py               # Paired DeLong, tie-safe vectorized AUROC, bootstraps, legacy SE
│   ├── wp06_ba_formal.py                  # Formal Target A simulation runner (--mode quick|formal)
│   ├── wp06_bb_formal.py                  # Formal Target B + 50,000 ANOVA runner (--mode quick|formal)
│   ├── wp16_05_bootstrap_audit.py         # Formal B = 60/500/2,000 bootstrap audit (--mode quick|formal)
│   ├── wp10_decision_framework.py         # Formal Appendix Rule A/B/C/D & 7.0% S1 rate (--mode quick|formal)
│   ├── nested_c_learning_curves.py        # Exact 5x3 nested-C CV evaluator (synthetic demo or approved arrays)
│   ├── simulate_fixed_scores.py           # Lightweight Target A pilot helper
│   ├── simulate_training_refit.py         # Lightweight Target B pilot helper
│   └── wp06_c_simulation.py               # Standalone Rule A/B/C comparison runner
├── data/
│   └── aggregate_results/                 # Aggregate (non-identifiable) summary tables
│       ├── Table_1_Cohorts_and_Endpoints.csv
│       ├── Table_2_Uncertainty_and_Inference_Summary.csv
│       ├── Table_S1_Bootstrap_Sensitivity.csv
│       ├── Table_S2_NestedC_Learning_Curves.csv
│       └── Table_S3_RuleD_Decision_Matrix.csv
└── tests/
    └── test_reproducibility.py            # Automated tie-AUROC, sign, quick-formal, and smoke tests
```

---

## Quick Start & Full Synthetic Reproduction

Tested on Windows 11 / Linux with **Python 3.10.20**.

### 1. Fast Smoke Check (`< 15 s`)

```bash
pip install -r requirements.txt
python reproducibility/run_synthetic_repro_demo.py
pytest -q tests/test_reproducibility.py
```

### 2. Formal Synthetic Reproduction Entrypoints

Run lightweight `--mode quick` verification (seconds) or full paper-scale `--mode formal` sweeps (multi-core parallel execution; formal sweeps take several minutes to ~1 hour depending on CPU cores):

```bash
# Module 1A: Target A (48 null x 5,000, 108 alt x 2,000, multiplicity m in {1, 6, 30})
python simulations/wp06_ba_formal.py --mode formal

# Module 1B: Target B crossed calibration + 500 x 100 = 50,000 ANOVA
python simulations/wp06_bb_formal.py --mode formal

# Module 1C: Inner bootstrap budget sensitivity audit (B in {60, 500, 2,000})
python simulations/wp16_05_bootstrap_audit.py --mode formal

# Module 3 (Appendix): Rule A/B/C vs tiered Rule D simulation & utility matrix
python simulations/wp10_decision_framework.py --mode formal
```
