# Reproducibility Manifest (`Paper 3: Small-Sample Computational Pathology Model Evaluation`)

This manifest maps every manuscript figure and table to its exact computational module, seed configuration, data access boundary, and executable command.

---

## 1. Module-to-Source Script Provenance

| Paper 3 Module | Manuscript Outputs | Executable Code & Config in This Repo | Core Seeds / Design Parameters | Data Access Boundary |
|---|---|---|---|---|
| **Module 1A: Target A Fixed-Score Calibration & Multiplicity** | `Figure 2`, `Table 2` | `simulations/wp06_ba_formal.py`, `simulations/inference_methods.py`, `configs/simulation_config.yaml` (`--mode quick \| formal`) | Seed `20261116`; `48` null × `5,000` + `108` alt × `2,000`, `B = 2,000`, `m in {1, 6, 30}`. Contrast: `AUC_A - AUC_B` (`delta_A_minus_B`) | `100%` synthetic (public) |
| **Module 1B: Target B Crossed Inference (`T0E1`, `T1E0`, `T1E1`) & `50,000` ANOVA** | `Figure 3`, `Table 2` | `simulations/wp06_bb_formal.py`, `simulations/fast_logreg.py`, `configs/simulation_config.yaml` (`--mode quick \| formal`) | Seed `20261117`; damped Newton-IRLS L2-LR (`p = 4` vs `p = 18`), `48` crossed cells, oracle truth (`0` for symmetric nulls; `N_pop = 15,000` × `250` train draws), `500 × 100 = 50,000` ANOVA. Contrast: `AUC_B - AUC_A` | `100%` synthetic (public) |
| **Module 1C: Inner Bootstrap Budget Audit (`B = 60, 500, 2,000`)** | `Figure 5`, `Additional file 1 (Table S1)` | `simulations/wp16_05_bootstrap_audit.py` (`--mode quick \| formal`) | `4` anchor scenarios, `150` sims/cell, oracle truth (`0` for symmetric null; `N_pop = 15,000` × `1,000` train draws). Contrast: `AUC_B - AUC_A` | `100%` synthetic (public) |
| **Module 2: Five-Endpoint `200`-Evaluation Nested-`C` Learning Curves** | `Figure 4`, `Table 1`, `Additional file 2 (Table S2)` | `simulations/nested_c_learning_curves.py` (exact evaluator), `reproducibility/run_synthetic_repro_demo.py` (synthetic demo), `data/aggregate_results/Table_S2_NestedC_Learning_Curves.csv` | Patients sorted by `patient_id`; size-indexed seeds `20261123 + 100 * i` for `i=0..4` (`N_max` uses `20261523`); outer 5-fold + inner 3-fold `C in {0.001..10.0}` (log-loss); `4,060` stepped pairs (`step = 5`) for Kendall's `tau`; mean-AUROC rank-1 vs rank-2 contrast distinct from modal win frequency | Restricted institutional WSI embeddings (`n = 196` pool, Ethics Approval `EC-LW26-308`); patient-level recalculation requires approved data |
| **Module 3 (Appendix): `Rule A/B/C/D` Decision Simulation** | `Additional file 3 (Table S3)`, `Additional file 4 (Figure S1)` | `simulations/wp10_decision_framework.py`, `configs/wp10_config.yaml` (`--mode quick \| formal`) | Seed `20261122`; `K = 4`, `N in {100, 200, 400, 600}`, `rho in {0.60, 0.90}`, `2,000` sims/cell × `5` splits, `delta_min_claim = 0.01`, `delta_cand_keep = 0.005` | `100%` synthetic (public) |

---

## 2. Verification & Reproduction Commands

- **Fast Smoke Test (`< 15 s`, zero restricted inputs):**
  ```bash
  python reproducibility/run_synthetic_repro_demo.py
  pytest -q tests/test_reproducibility.py
  ```
- **Formal Synthetic Runs:** Pass `--mode formal` to `simulations/wp06_ba_formal.py`, `simulations/wp06_bb_formal.py`, `simulations/wp16_05_bootstrap_audit.py`, and `simulations/wp10_decision_framework.py`. Outputs are saved under `outputs/`.
