"""Public reproducibility, numerical tie-handling, sign, and quick-formal tests."""
from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_DIR = REPO_ROOT / "simulations"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))


def test_simulation_modules_importable() -> None:
    for mod_name in [
        "fast_logreg",
        "inference_methods",
        "nested_c_learning_curves",
        "simulate_fixed_scores",
        "simulate_training_refit",
        "wp06_ba_formal",
        "wp06_bb_formal",
        "wp06_c_simulation",
        "wp10_decision_framework",
        "wp16_05_bootstrap_audit",
    ]:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_auc_batch_sorted_handles_ties_and_permutations() -> None:
    from inference_methods import auc_batch_sorted

    # Exact 2 positive + 2 negative with all tied predictions -> AUROC must be 0.5 regardless of order
    y_mat = np.array([
        [1, 1, 0, 0],
        [0, 0, 1, 1],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
    ], dtype=int)
    s_tied = np.full((4, 4), 0.5, dtype=float)
    aucs_tied = auc_batch_sorted(y_mat, s_tied)
    assert np.allclose(aucs_tied, 0.5, atol=1e-12), f"Tie failure: {aucs_tied}"

    # Partial ties & random permutations must match sklearn roc_auc_score identically
    rng = np.random.default_rng(20261211)
    y_base = np.array([1, 1, 1, 0, 0, 0, 1, 0, 1, 0], dtype=int)
    s_base = np.array([0.8, 0.8, 0.4, 0.4, 0.4, 0.1, 0.9, 0.1, 0.7, 0.7], dtype=float)
    expected = roc_auc_score(y_base, s_base)
    perms = np.array([rng.permutation(len(y_base)) for _ in range(12)])
    aucs_perm = auc_batch_sorted(y_base[perms], s_base[perms])
    assert np.allclose(aucs_perm, expected, atol=1e-12)


def test_contrast_sign_consistency() -> None:
    from inference_methods import evaluate_fixed_pair_fast, paired_bootstrap_fixed, paired_delong_test
    from simulate_fixed_scores import generate_binormal_pair

    rng = np.random.default_rng(20261211)
    y, s_a, s_b = generate_binormal_pair(n=200, prevalence=0.5, auc_a=0.78, delta_auc=0.08, rho=0.60, rng=rng)
    res_ab = paired_delong_test(y, s_a, s_b, contrast="A_minus_B")
    res_ba = paired_delong_test(y, s_a, s_b, contrast="B_minus_A")
    true_ab = roc_auc_score(y, s_a) - roc_auc_score(y, s_b)
    assert abs(float(res_ab["delta"]) - true_ab) < 1e-12
    assert abs(float(res_ba["delta"]) + true_ab) < 1e-12
    assert res_ab["contrast_definition"] == "AUC_A - AUC_B"
    assert res_ba["contrast_definition"] == "AUC_B - AUC_A"

    bt_ab = paired_bootstrap_fixed(y, s_a, s_b, n_boot=60, rng=np.random.default_rng(7), stratified=True, contrast="A_minus_B")
    bt_ba = paired_bootstrap_fixed(y, s_a, s_b, n_boot=60, rng=np.random.default_rng(7), stratified=True, contrast="B_minus_A")
    assert abs(float(bt_ab["ci_lo"]) + float(bt_ba["ci_hi"])) < 1e-12

    fast_ba = evaluate_fixed_pair_fast(y, s_a, s_b, n_boot=60, rng=np.random.default_rng(7), rho_legacy=0.60, contrast="B_minus_A")
    assert fast_ba["Paired_DeLong"]["contrast_definition"] == "AUC_B - AUC_A"
    assert abs(float(fast_ba["Paired_DeLong"]["delta"]) + true_ab) < 1e-12


def test_aggregate_tables_present_and_nonempty() -> None:
    agg_dir = REPO_ROOT / "data" / "aggregate_results"
    expected = [
        "Table_1_Cohorts_and_Endpoints.csv",
        "Table_2_Uncertainty_and_Inference_Summary.csv",
        "Table_S1_Bootstrap_Sensitivity.csv",
        "Table_S2_NestedC_Learning_Curves.csv",
        "Table_S3_RuleD_Decision_Matrix.csv",
    ]
    for fn in expected:
        fp = agg_dir / fn
        assert fp.exists() and fp.stat().st_size > 0
        df = pd.read_csv(fp)
        assert len(df) > 0
    df_s2 = pd.read_csv(agg_dir / "Table_S2_NestedC_Learning_Curves.csv")
    assert "Mean_AUROC_Leader_Encoder" in df_s2.columns
    assert "Mean_AUROC_RunnerUp_Encoder" in df_s2.columns
    assert "Mean_Leader_vs_RunnerUp_Paired_Delta" in df_s2.columns
    assert "RunnerUp_Encoder" not in df_s2.columns
    assert (df_s2["Mean_AUROC_Leader_Encoder"] != df_s2["Mean_AUROC_RunnerUp_Encoder"]).all()


def test_formal_synthetic_quick_modes_run_end_to_end(tmp_path: Path) -> None:
    from nested_c_learning_curves import evaluate_nested_c_learning_curve_cell
    from wp06_ba_formal import run_target_a
    from wp06_bb_formal import run_target_b
    from wp10_decision_framework import run_wp10_synthetic
    from wp16_05_bootstrap_audit import run_bootstrap_audit

    ra = run_target_a(REPO_ROOT / "configs" / "simulation_config.yaml", tmp_path / "target_a", mode="quick")
    assert set(["Paired_DeLong", "Boot_Simple", "Boot_Stratified", "Legacy_LatentRho"]) <= set(ra["null"]["Method"])
    assert (ra["null"]["Delta_Definition"] == "AUC_A_minus_AUC_B").all()

    rb = run_target_b(REPO_ROOT / "configs" / "simulation_config.yaml", tmp_path / "target_b", mode="quick")
    assert "T1E1_Crossed_TrainBoot_TestBoot" in set(rb["calib"]["Method"])
    assert (rb["anova"]["Delta_Definition"] == "AUC_B_minus_AUC_A").all()

    rc = run_bootstrap_audit(tmp_path / "boot_audit", mode="quick")
    assert len(rc) > 0 and set(["T0E1_Boot_TestOnly", "T1E1_Crossed_TrainBoot_TestBoot"]) == set(rc["Method"])

    rd = run_wp10_synthetic(REPO_ROOT / "configs" / "wp10_config.yaml", tmp_path / "wp10", mode="quick")
    assert "RuleD_Tiered_CandidateAware" in set(rd["sim"]["Rule"])
    assert len(rd["utility"]) > 0

    rng = np.random.default_rng(42)
    y_syn = rng.binomial(1, 0.5, size=60)
    feats_syn = {e: rng.normal(size=(60, 8)) for e in ["EncA", "EncB", "EncC", "EncD"]}
    lc_row = evaluate_nested_c_learning_curve_cell("SYN", 60, feats_syn, y_syn, ["EncA", "EncB", "EncC", "EncD"], n_evals=4, seed=42)
    assert "Top1_Selection_Frequency_Pct" in lc_row and "Mean_Pairwise_Kendall_Tau" in lc_row
    assert "Mean_AUROC_Leader_Encoder" in lc_row and "Mean_AUROC_RunnerUp_Encoder" in lc_row
    assert "Mean_Leader_vs_RunnerUp_Paired_Delta" in lc_row
    assert lc_row["Kendall_Tau_Pair_Count"] == 6


def test_no_local_paths_or_patient_leaks_in_repo() -> None:
    this_file = Path(__file__).resolve()
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file() or p.resolve() == this_file:
            continue
        if p.suffix.lower() not in {".py", ".md", ".yaml", ".yml", ".txt", ".json", ".csv"}:
            continue
        if any(part in {"__pycache__", ".pytest_cache", "outputs"} for part in p.parts):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not re.search(r"[A-Za-z]:[/\\](?:MyDemo|Users|Load_Data)", txt), f"Local machine path in {p}"
        assert ("GCLH" + "_") not in txt, f"Patient ID prefix in {p}"


def test_synthetic_demo_runs_and_writes_valid_json() -> None:
    demo_script = REPO_ROOT / "reproducibility" / "run_synthetic_repro_demo.py"
    proc = subprocess.run([sys.executable, str(demo_script)], capture_output=True, text=True, check=True)
    assert proc.returncode == 0
    out_fp = REPO_ROOT / "reproducibility" / "synthetic_demo_smoke_output.json"
    data = json.loads(out_fp.read_text(encoding="utf-8"))
    assert data["status"] == "OK"
    for key in ["target_a_demo", "target_b_anova_demo", "nested_c_stability_demo", "decision_tradeoff_demo"]:
        assert key in data
    assert data["target_a_demo"]["contrast_definition"] == "AUC_B_minus_AUC_A"
    assert "s1_null_rule_d_false_claim_pct" in data["decision_tradeoff_demo"]
