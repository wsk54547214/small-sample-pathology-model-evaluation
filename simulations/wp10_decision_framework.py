"""Formal appendix simulation comparing Rule A/B/C and exploratory tiered Rule D."""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent


def _d_from_auc(auc: float) -> float:
    return float(np.sqrt(2.0) * norm.ppf(np.clip(auc, 1e-6, 1.0 - 1e-6)))


def _delong_4models(y: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = y == 1
    neg = ~pos
    m = int(pos.sum())
    k = int(neg.sum())
    K = scores.shape[0]
    V10 = np.empty((K, m), dtype=float)
    V01 = np.empty((K, k), dtype=float)
    aucs = np.empty(K, dtype=float)
    for idx in range(K):
        sp = scores[idx, pos]
        sn = scores[idx, neg]
        M = (sp[:, None] > sn[None, :]).astype(float) + 0.5 * (sp[:, None] == sn[None, :])
        V10[idx] = M.mean(axis=1)
        V01[idx] = M.mean(axis=0)
        aucs[idx] = float(V10[idx].mean())
    S = np.cov(V10, ddof=1) / m + np.cov(V01, ddof=1) / k
    return aucs, S


def _worker_wp10_cell(task: tuple[str, list[float], int, float, float, int, int, float, float, int]) -> list[dict[str, Any]]:
    sc_name, true_aucs, n, prev, rho, n_sim, n_rep, dm_claim, dcand_keep, seed = task
    rng = np.random.default_rng(seed)
    K = len(true_aucs)
    d_vec = np.array([_d_from_auc(a) for a in true_aucs], dtype=float)
    is_complex_adv = sc_name in {"S3_Modest_Complex", "S4_Clear_Complex"}
    true_best = float(max(true_aucs))
    true_simple = float(true_aucs[0])

    n_pos = int(round(n * prev))
    sqrt_r = np.sqrt(rho)
    sqrt_1mr = np.sqrt(max(1.0 - rho, 0.0))

    rules = ["RuleA_SingleSplit", "RuleB_RepeatedCV5", "RuleC_StrictRevert_m0.01", "RuleD_Tiered_CandidateAware"]
    stats = {
        r: {
            "n_adopt_complex": 0,
            "n_retain_cand": 0,
            "n_prefer_simple": 0,
            "n_withhold_rank": 0,
            "false_superiority_claim": 0,
            "true_complex_retained_or_adopted": 0,
            "wrong_final_complex": 0,
            "missed_gain": 0,
            "deployed_true_auc_sum": 0.0,
            "cand_true_auc_sum": 0.0,
        }
        for r in rules
    }

    t0 = time.perf_counter()
    for _ in range(n_sim):
        y = np.zeros(n, dtype=int)
        y[:n_pos] = 1
        rng.shuffle(y)
        z_common = rng.normal(size=n)
        eps_k = rng.normal(size=(K, n))
        scores_base = sqrt_r * z_common[None, :] + sqrt_1mr * eps_k + d_vec[:, None] * y[None, :]

        split_aucs = np.empty((n_rep, K), dtype=float)
        S_first = None
        for r_idx in range(n_rep):
            jit = rng.normal(0.0, 0.012, size=(K, n))
            jit[0] *= 0.5
            ak, S_k = _delong_4models(y, scores_base + jit)
            split_aucs[r_idx] = ak
            if r_idx == 0:
                S_first = S_k

        aucs_1 = split_aucs[0]
        aucs_b = split_aucs.mean(axis=0)

        pk_a = int(np.argmax(aucs_1))
        if pk_a > 0:
            stats["RuleA_SingleSplit"]["n_adopt_complex"] += 1
            stats["RuleA_SingleSplit"]["false_superiority_claim"] += int(not is_complex_adv)
            stats["RuleA_SingleSplit"]["wrong_final_complex"] += int(not is_complex_adv)
            stats["RuleA_SingleSplit"]["true_complex_retained_or_adopted"] += int(is_complex_adv and pk_a == int(np.argmax(true_aucs)))
        else:
            stats["RuleA_SingleSplit"]["n_prefer_simple"] += 1
            stats["RuleA_SingleSplit"]["missed_gain"] += int(is_complex_adv)
        stats["RuleA_SingleSplit"]["deployed_true_auc_sum"] += true_aucs[pk_a]
        stats["RuleA_SingleSplit"]["cand_true_auc_sum"] += true_aucs[pk_a]

        pk_b = int(np.argmax(aucs_b))
        if pk_b > 0:
            stats["RuleB_RepeatedCV5"]["n_adopt_complex"] += 1
            stats["RuleB_RepeatedCV5"]["false_superiority_claim"] += int(not is_complex_adv)
            stats["RuleB_RepeatedCV5"]["wrong_final_complex"] += int(not is_complex_adv)
            stats["RuleB_RepeatedCV5"]["true_complex_retained_or_adopted"] += int(is_complex_adv and pk_b == int(np.argmax(true_aucs)))
        else:
            stats["RuleB_RepeatedCV5"]["n_prefer_simple"] += 1
            stats["RuleB_RepeatedCV5"]["missed_gain"] += int(is_complex_adv)
        stats["RuleB_RepeatedCV5"]["deployed_true_auc_sum"] += true_aucs[pk_b]
        stats["RuleB_RepeatedCV5"]["cand_true_auc_sum"] += true_aucs[pk_b]

        j_star = 1 + int(np.argmax(aucs_b[1:]))
        diff_star = float(aucs_b[j_star] - aucs_b[0])  # Challenger j* minus Simple 0
        se_star = float(np.sqrt(max(S_first[j_star, j_star] + S_first[0, 0] - 2.0 * S_first[j_star, 0], 1e-10)))
        ci_low_holm = diff_star - 2.394 * se_star
        ci_low_nom = diff_star - 1.960 * se_star

        if ci_low_holm > dm_claim:
            pk_c = j_star
            stats["RuleC_StrictRevert_m0.01"]["n_adopt_complex"] += 1
            stats["RuleC_StrictRevert_m0.01"]["false_superiority_claim"] += int(not is_complex_adv)
            stats["RuleC_StrictRevert_m0.01"]["wrong_final_complex"] += int(not is_complex_adv)
            stats["RuleC_StrictRevert_m0.01"]["true_complex_retained_or_adopted"] += int(is_complex_adv)
        else:
            pk_c = 0
            stats["RuleC_StrictRevert_m0.01"]["n_prefer_simple"] += 1
            stats["RuleC_StrictRevert_m0.01"]["missed_gain"] += int(is_complex_adv)
        stats["RuleC_StrictRevert_m0.01"]["deployed_true_auc_sum"] += true_aucs[pk_c]
        stats["RuleC_StrictRevert_m0.01"]["cand_true_auc_sum"] += true_aucs[pk_c]

        split_winners = np.argmax(split_aucs, axis=1)
        win_freq_j = float(np.mean(split_aucs[:, j_star] > split_aucs[:, 0]))
        rank_unstable = len(set(split_winners.tolist())) >= 3 or win_freq_j < 0.6

        if (ci_low_holm > dm_claim) or (diff_star >= 0.05 and ci_low_nom > 0.0 and win_freq_j >= 0.8):
            stats["RuleD_Tiered_CandidateAware"]["n_adopt_complex"] += 1
            stats["RuleD_Tiered_CandidateAware"]["false_superiority_claim"] += int(not is_complex_adv)
            stats["RuleD_Tiered_CandidateAware"]["wrong_final_complex"] += int(not is_complex_adv)
            stats["RuleD_Tiered_CandidateAware"]["true_complex_retained_or_adopted"] += int(is_complex_adv)
            stats["RuleD_Tiered_CandidateAware"]["deployed_true_auc_sum"] += true_aucs[j_star]
            stats["RuleD_Tiered_CandidateAware"]["cand_true_auc_sum"] += true_aucs[j_star]
        elif diff_star >= dcand_keep and (win_freq_j >= 0.8 or diff_star >= 0.020):
            stats["RuleD_Tiered_CandidateAware"]["n_retain_cand"] += 1
            stats["RuleD_Tiered_CandidateAware"]["true_complex_retained_or_adopted"] += int(is_complex_adv)
            stats["RuleD_Tiered_CandidateAware"]["deployed_true_auc_sum"] += true_simple
            stats["RuleD_Tiered_CandidateAware"]["cand_true_auc_sum"] += true_aucs[j_star]
        elif rank_unstable and abs(diff_star) < 0.015:
            stats["RuleD_Tiered_CandidateAware"]["n_withhold_rank"] += 1
            if is_complex_adv:
                stats["RuleD_Tiered_CandidateAware"]["missed_gain"] += 1
            stats["RuleD_Tiered_CandidateAware"]["deployed_true_auc_sum"] += true_simple
            stats["RuleD_Tiered_CandidateAware"]["cand_true_auc_sum"] += true_simple
        else:
            stats["RuleD_Tiered_CandidateAware"]["n_prefer_simple"] += 1
            if is_complex_adv:
                stats["RuleD_Tiered_CandidateAware"]["missed_gain"] += 1
            stats["RuleD_Tiered_CandidateAware"]["deployed_true_auc_sum"] += true_simple
            stats["RuleD_Tiered_CandidateAware"]["cand_true_auc_sum"] += true_simple

    wall = time.perf_counter() - t0
    out_rows = []
    for r in rules:
        st = stats[r]
        mean_dep = st["deployed_true_auc_sum"] / n_sim
        mean_cand = st["cand_true_auc_sum"] / n_sim
        complex_use_rate = st["n_adopt_complex"] / n_sim
        out_rows.append({
            "Scenario": sc_name,
            "N": n,
            "Rho": rho,
            "Rule": r,
            "Delta_Definition": "AUC_Challenger_minus_AUC_Simple",
            "N_Sim": n_sim,
            "Adopt_Complex_Pct": round(100.0 * st["n_adopt_complex"] / n_sim, 2),
            "Retain_Candidate_Pct": round(100.0 * st["n_retain_cand"] / n_sim, 2),
            "Prefer_Simple_Pct": round(100.0 * st["n_prefer_simple"] / n_sim, 2),
            "Withhold_Rank_Pct": round(100.0 * st["n_withhold_rank"] / n_sim, 2),
            "False_Superiority_Claim_Pct": round(100.0 * st["false_superiority_claim"] / n_sim, 2),
            "True_Signal_Retained_Or_Adopted_Pct": round(100.0 * st["true_complex_retained_or_adopted"] / n_sim, 2) if is_complex_adv else np.nan,
            "Hard_Missed_Gain_Pct": round(100.0 * st["missed_gain"] / n_sim, 2) if is_complex_adv else np.nan,
            "Expected_Deployed_AUROC": round(mean_dep, 5),
            "Expected_CandidatePool_AUROC": round(mean_cand, 5),
            "Oracle_Best_AUROC": round(true_best, 5),
            "Candidate_Regret": round(true_best - mean_cand, 5),
            "Complex_Deploy_Rate": round(complex_use_rate, 4),
            "Wall_Sec": round(wall, 2),
        })
    return out_rows


def run_wp10_synthetic(cfg_path: Path, out_dir: Path, mode: str = "quick") -> dict[str, pd.DataFrame]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = cfg["simulation"]

    if mode == "quick":
        tasks = [
            (sc_name, [float(a) for a in aucs], 200, float(sim["prevalence"]), 0.60, 120, int(sim["n_cv_repeats"]),
             float(sim["delta_min_claim"]), float(sim["delta_cand_keep"]), int(sim["seed"]) + s_idx * 1000 + 100)
            for s_idx, (sc_name, aucs) in enumerate(sim["scenarios"].items())
        ]
        n_workers = 1
    else:
        tasks = []
        for s_idx, (sc_name, aucs) in enumerate(sim["scenarios"].items()):
            for n_i, n in enumerate(sim["sample_sizes"]):
                for r_i, rho in enumerate(sim["within_class_corr"]):
                    seed = int(sim["seed"]) + s_idx * 1000 + n_i * 100 + r_i
                    tasks.append((
                        sc_name, [float(a) for a in aucs], int(n), float(sim["prevalence"]),
                        float(rho), int(sim["n_sim_per_cell"]), int(sim["n_cv_repeats"]),
                        float(sim["delta_min_claim"]), float(sim["delta_cand_keep"]), seed,
                    ))
        n_workers = min(len(tasks), max(1, (os.cpu_count() or 8) - 2))

    all_rows = []
    if n_workers == 1 or len(tasks) <= 2:
        for t in tasks:
            all_rows.extend(_worker_wp10_cell(t))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for fut in as_completed([ex.submit(_worker_wp10_cell, t) for t in tasks]):
                all_rows.extend(fut.result())

    df_sim = pd.DataFrame(all_rows).sort_values(["Scenario", "Rho", "N", "Rule"]).reset_index(drop=True)
    df_sim.to_csv(out_dir / "wp10_tiered_decision_simulation.csv", index=False, encoding="utf-8-sig")

    sens_rows = []
    sub_n200 = df_sim[(df_sim["N"] == 200) & (df_sim["Rho"] == 0.6)].copy()
    for lam_c in sim["complexity_costs"]:
        for fp_pen in sim["false_claim_penalties"]:
            for rname, grp in sub_n200.groupby("Rule"):
                mean_cand_gain = float((grp["Expected_CandidatePool_AUROC"] - 0.72).mean())
                mean_comp_rate = float(grp["Complex_Deploy_Rate"].mean())
                mean_false_claim = float((grp["False_Superiority_Claim_Pct"] / 100.0).mean())
                net_util = mean_cand_gain - float(lam_c) * mean_comp_rate - float(fp_pen) * mean_false_claim
                sens_rows.append({
                    "N": 200,
                    "Rho": 0.6,
                    "Complexity_Cost_Lambda": float(lam_c),
                    "False_Claim_Penalty": float(fp_pen),
                    "Rule": rname,
                    "Mean_AUROC_Gain_Over_Base": round(mean_cand_gain, 5),
                    "Mean_Complex_Deploy_Rate": round(mean_comp_rate, 4),
                    "Mean_False_Claim_Rate": round(mean_false_claim, 4),
                    "Net_Decision_Utility": round(net_util, 5),
                })
    df_sens = pd.DataFrame(sens_rows).sort_values(
        ["Complexity_Cost_Lambda", "False_Claim_Penalty", "Net_Decision_Utility"],
        ascending=[True, True, False],
    ).reset_index(drop=True)
    df_sens.to_csv(out_dir / "wp10_cost_penalty_utility_matrix.csv", index=False, encoding="utf-8-sig")
    return {"sim": df_sim, "utility": df_sens}


def main() -> None:
    parser = argparse.ArgumentParser(description="Formal appendix Rule A/B/C/D synthetic simulation.")
    parser.add_argument("--mode", choices=["quick", "formal"], default="quick")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "wp10_config.yaml")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "decision_framework")
    args = parser.parse_args()
    res = run_wp10_synthetic(args.config, args.out_dir, mode=args.mode)
    print(f"WP10 synthetic ({args.mode}) complete: sim={len(res['sim'])} rows, utility={len(res['utility'])} rows -> {args.out_dir}")


if __name__ == "__main__":
    main()
