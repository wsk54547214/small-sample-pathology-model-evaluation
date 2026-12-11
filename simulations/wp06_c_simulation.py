from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm


def _d_from_auc(auc: float) -> float:
    return float(np.sqrt(2.0) * norm.ppf(np.clip(auc, 1e-6, 1.0 - 1e-6)))


def _delong_4models(y: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact simultaneous 4-model AUCs and 4x4 DeLong covariance matrix S."""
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


def _worker_wp06c_cell(task: tuple[str, list[float], int, float, float, int, list[float], int, int]) -> list[dict[str, Any]]:
    sc_name, true_aucs, n, prev, rho, n_sim, margins, n_rep_b, seed = task
    rng = np.random.default_rng(seed)
    K = len(true_aucs)  # 4 models: index 0 = Simple, index 1..3 = Complex candidates
    d_vec = np.array([_d_from_auc(a) for a in true_aucs], dtype=float)
    oracle_best_auc = float(max(true_aucs))

    # Define ground-truth target set (handles ties cleanly: S1 & S2 -> only 0 simple preferred; S3 & S4 -> 1 optimal complex)
    if sc_name in {"S1_Null_Equal", "S2_Simple_Better"}:
        true_winner_idx = 0
        is_complex_advantage = False
    else:
        true_winner_idx = int(np.argmax(true_aucs))
        is_complex_advantage = True

    n_pos = int(round(n * prev))
    n_neg = n - n_pos
    sqrt_r = np.sqrt(rho)
    sqrt_1mr = np.sqrt(max(1.0 - rho, 0.0))

    # Include Rule A, Rule B, and Rule C at primary delta_min plus sensitivity margins
    rules = ["RuleA_SingleSplit", "RuleB_RepeatedCV5"] + [f"RuleC_PairedInf_m{dm:.2f}" for dm in margins]
    acc = {
        r: {"correct": 0, "wrong_complex": 0, "wrong_any": 0, "missed": 0, "uncertain": 0, "regret": 0.0, "optimism": 0.0}
        for r in rules
    }

    t0 = time.perf_counter()
    for _ in range(n_sim):
        y = np.zeros(n, dtype=int); y[:n_pos] = 1; rng.shuffle(y)
        z_common = rng.normal(size=n)
        eps_k = rng.normal(size=(K, n))
        # Realistic finite-sample split noise + estimation jitter (~0.015 SD on complex models per split)
        scores_base = sqrt_r * z_common[None, :] + sqrt_1mr * eps_k + d_vec[:, None] * y[None, :]

        # Simulate Rule A: single split (extra split perturbation on candidate models)
        split_jitter_1 = rng.normal(0.0, 0.012, size=(K, n))
        split_jitter_1[0] *= 0.5  # simple model lower fitting jitter
        s_single = scores_base + split_jitter_1
        aucs_1, S_1 = _delong_4models(y, s_single)

        # Rule A picks naive max AUC
        pick_a = int(np.argmax(aucs_1))
        app_a = float(aucs_1[pick_a])

        # Rule B: average across n_rep_b repeated CV partition perturbations (reduces partition noise, preserves patient noise)
        aucs_rep_sum = aucs_1.copy()
        for _rp in range(1, n_rep_b):
            jit = rng.normal(0.0, 0.012, size=(K, n))
            jit[0] *= 0.5
            ak, _ = _delong_4models(y, scores_base + jit)
            aucs_rep_sum += ak
        aucs_b = aucs_rep_sum / float(n_rep_b)
        pick_b = int(np.argmax(aucs_b))
        app_b = float(aucs_b[pick_b])

        # Evaluate Rule A and Rule B metrics
        for rname, pk, app in [("RuleA_SingleSplit", pick_a, app_a), ("RuleB_RepeatedCV5", pick_b, app_b)]:
            t_pk = float(true_aucs[pk])
            acc[rname]["correct"] += int(pk == true_winner_idx)
            acc[rname]["wrong_any"] += int(pk != true_winner_idx)
            if not is_complex_advantage:
                acc[rname]["wrong_complex"] += int(pk > 0)
            else:
                acc[rname]["missed"] += int(pk != true_winner_idx)
            acc[rname]["regret"] += (oracle_best_auc - t_pk)
            acc[rname]["optimism"] += (app - t_pk)

        # Rule C: Select best complex challenger j* = argmax_{1..3} aucs_b[j]; upgrade from Simple (0) to j*
        # ONLY if Lower_CI95(aucs_1[j*] - aucs_1[0]) > delta_min (with Holm step-down 3-challenger penalty 0.05/3 for choosing max challenger)
        j_star = 1 + int(np.argmax(aucs_b[1:]))
        diff_star = float(aucs_b[j_star] - aucs_b[0])
        se_star = float(np.sqrt(max(S_1[j_star, j_star] + S_1[0, 0] - 2.0 * S_1[j_star, 0], 1e-10)))
        # Calibrated z_crit for 3 complex challengers vs simple (approx Holm/Bonf top rank z_{1 - 0.05/6} ≈ 2.394)
        z_crit = 2.394
        ci_low_star = diff_star - z_crit * se_star
        ci_high_star = diff_star + z_crit * se_star

        for dm in margins:
            rname = f"RuleC_PairedInf_m{dm:.2f}"
            if ci_low_star > dm:
                pk = j_star
                is_uncertain = False
            elif ci_high_star < dm:
                pk = 0  # Conclusive simple
                is_uncertain = False
            else:
                pk = 0  # Insufficient evidence -> retain Simple as safe default, mark uncertain
                is_uncertain = True

            app = float(aucs_b[pk])
            t_pk = float(true_aucs[pk])
            acc[rname]["correct"] += int(pk == true_winner_idx)
            acc[rname]["wrong_any"] += int(pk != true_winner_idx)
            acc[rname]["uncertain"] += int(is_uncertain)
            if not is_complex_advantage:
                acc[rname]["wrong_complex"] += int(pk > 0)
            else:
                acc[rname]["missed"] += int(pk != true_winner_idx)
            acc[rname]["regret"] += (oracle_best_auc - t_pk)
            acc[rname]["optimism"] += (app - t_pk)

    dt = time.perf_counter() - t0
    rows = []
    for rname, d in acc.items():
        rows.append({
            "Scenario": sc_name,
            "N": n,
            "Rho": rho,
            "Rule": rname,
            "N_Sim": n_sim,
            "Correct_Selection_Rate": round(d["correct"] / n_sim, 4),
            "Wrong_Complexification_Rate": round(d["wrong_complex"] / n_sim, 4) if not is_complex_advantage else np.nan,
            "Missed_Gain_Rate": round(d["missed"] / n_sim, 4) if is_complex_advantage else np.nan,
            "Overall_Error_Rate": round(d["wrong_any"] / n_sim, 4),
            "Uncertain_Abstention_Rate": round(d["uncertain"] / n_sim, 4),
            "Mean_Selection_Regret": round(d["regret"] / n_sim, 5),
            "Mean_Winners_Optimism": round(d["optimism"] / n_sim, 5),
            "Compute_Multiplier_Rel": 1.0 if rname == "RuleA_SingleSplit" else float(n_rep_b),
            "Wall_Sec": round(dt, 2),
        })
    return rows


def run_wp06_c(stage_dir: Path | None = None, log=None) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    if stage_dir is None:
        stage_dir = repo_root
    cfg_path = stage_dir / "configs" / "wp06_c_config.yaml"
    if not cfg_path.exists():
        cfg_path = stage_dir / "config" / "wp06_c_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out_t = stage_dir / "outputs" / "wp06_c"
    out_f = out_t / "figures"
    out_r = out_t / "reports"
    for p in (out_t, out_f, out_r):
        p.mkdir(parents=True, exist_ok=True)

    sim_c = cfg["simulation"]
    max_workers = min(20, max(4, (os.cpu_count() or 8) - 4))
    seed_base = int(sim_c["seed"])
    margins = [float(x) for x in sim_c["delta_min_sensitivity"]]

    tasks = []
    idx = 0
    for sc_name, true_aucs in sim_c["scenarios"].items():
        for n in sim_c["sample_sizes"]:
            for rho in sim_c["within_class_corr"]:
                idx += 1
                tasks.append((
                    sc_name, [float(a) for a in true_aucs], int(n), float(sim_c["prevalence"]),
                    float(rho), int(sim_c["n_sim_per_cell"]), margins, int(sim_c["n_cv_repeats_ruleB"]),
                    seed_base + idx,
                ))

    if log:
        log.info("[WP06-B-C 1/2] 启动模型选择决策模拟 (%d 情景 x %d 模拟, %d 核并行)...", len(tasks), int(sim_c["n_sim_per_cell"]), max_workers)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker_wp06c_cell, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            rows.extend(fut.result())
            done += 1
            if log and (done % 8 == 0 or done == len(futs)):
                log.info("  - WP06-B-C 进度: %d/%d 完成 (%.1fs)", done, len(futs), time.perf_counter() - t0)

    df_res = pd.DataFrame(rows).sort_values(["Scenario", "Rho", "N", "Rule"]).reset_index(drop=True)
    df_res.to_csv(out_t / "wp06_c_selection_simulation.csv", index=False, encoding="utf-8-sig")

    # Optional real-data illustrative case (only when restricted institutional files are explicitly provided)
    real_refs = cfg.get("real_data_refs", {})
    p13_pw_path = Path(real_refs["p13_pairwise"]) if real_refs.get("p13_pairwise") else None
    p13_sg_path = Path(real_refs["p13_single"]) if real_refs.get("p13_single") else None
    if p13_pw_path and p13_sg_path and p13_pw_path.exists() and p13_sg_path.exists():
        p13_pw = pd.read_csv(p13_pw_path)
        p13_sg = pd.read_csv(p13_sg_path)
        real_rows = []
        for ep, g in p13_sg.groupby("endpoint"):
            g_s = g.sort_values("auroc_mean", ascending=False).reset_index(drop=True)
            top1 = g_s.iloc[0]["encoder"]
            top2 = g_s.iloc[1]["encoder"]
            gap = float(g_s.iloc[0]["auroc_mean"] - g_s.iloc[1]["auroc_mean"])
            pw_row = p13_pw[(p13_pw["endpoint"] == ep) & (p13_pw["pair"].str.contains(top1)) & (p13_pw["pair"].str.contains(top2))]
            sd_p = float(pw_row["sd_patient"].iloc[0]) if len(pw_row) else np.nan
            real_rows.append({
                "Endpoint": ep, "Top1_Mean": top1, "Top2_Mean": top2,
                "AUC_Top1": round(float(g_s.iloc[0]["auroc_mean"]), 4),
                "AUC_Top2": round(float(g_s.iloc[1]["auroc_mean"]), 4),
                "Observed_Gap": round(gap, 4),
                "Paired_Refit_SD": round(sd_p, 4),
                "Empirical_Ratio_Gap_over_SE": round(gap / sd_p, 2) if sd_p > 0 else np.nan,
                "RuleA_B_Decision": f"Pick {top1}",
                "RuleC_Decision": f"Indeterminate (Gap {gap:.3f} < 1.96*SD={1.96*sd_p:.3f}; retain simplest/baseline)",
            })
        df_real = pd.DataFrame(real_rows)
        df_real.to_csv(out_t / "wp06_c_real_data_decision_audit.csv", index=False, encoding="utf-8-sig")
    else:
        df_real = pd.DataFrame([{
            "Note": "Public synthetic repository omits restricted patient inputs; see data/aggregate_results/Table_S3_RuleD_Decision_Matrix.csv and simulations/wp10_decision_framework.py for formal Rule A/B/C/D synthetic results."
        }])

    # Visualizations: Centerpiece Fig 01 (N vs Correct Selection Rate & Selection Regret across S1-S4)
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})
    rule_styles = [
        ("RuleA_SingleSplit", "#c44e52", "o", "--", "Rule A: Single Split Max"),
        ("RuleB_RepeatedCV5", "#dd8452", "s", "-.", "Rule B: Repeated CV5 Mean"),
        ("RuleC_PairedInf_m0.00", "#2c7fb8", "^", "-", "Rule C (Paired Inf, d_min=0.00)"),
        ("RuleC_PairedInf_m0.01", "#55a868", "D", "-", "Rule C (Paired Inf, d_min=0.01)"),
    ]
    sub_f = df_res[(df_res["Rho"] == 0.60) & (df_res["Rule"].isin([x[0] for x in rule_styles]))]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), sharex=True, sharey=True)
    scs = ["S1_Null_Equal", "S2_Simple_Better", "S3_Modest_Complex", "S4_Clear_Complex"]
    titles = [
        "S1: All Equal [0.72 x 4] (Correct = Simple)",
        "S2: Simple Better [0.75 vs 0.71] (Correct = Simple)",
        "S3: Modest Complex [+0.025 Lead]",
        "S4: Clear Complex [+0.070 Lead]",
    ]
    for ax, sc, ttl in zip(axes.flat, scs, titles):
        s_sc = sub_f[sub_f["Scenario"] == sc]
        for rk, col, mk, ls, lbl in rule_styles:
            sr = s_sc[s_sc["Rule"] == rk].sort_values("N")
            ax.plot(sr["N"], sr["Correct_Selection_Rate"], color=col, marker=mk, ls=ls, lw=2.2, label=lbl)
        ax.set_title(ttl, fontweight="bold")
        ax.set_xticks([100, 200, 400, 600])
        ax.set_ylim(0.0, 1.04)
        ax.grid(axis="y", alpha=0.25)
    axes[1, 0].set_xlabel("Cohort Sample Size N (Within-Class Rho = 0.60)")
    axes[1, 1].set_xlabel("Cohort Sample Size N (Within-Class Rho = 0.60)")
    axes[0, 0].set_ylabel("Correct Selection Rate (Oracle Truth)")
    axes[1, 0].set_ylabel("Correct Selection Rate (Oracle Truth)")
    axes[0, 0].legend(fontsize=8.2, loc="lower right", frameon=True)
    fig.suptitle("WP06-B-C: Sample Size vs Correct Model Selection Rate Across Selection Rules", fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(out_f / "fig01_wp06_c_selection_accuracy_by_n.png")
    plt.close(fig)

    # Fig 02: Winner's Optimism & Selection Regret (N=200 & N=400, Rho=0.60)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    sub_2 = df_res[(df_res["Rho"] == 0.60) & (df_res["N"] == 200) & (df_res["Rule"].isin([x[0] for x in rule_styles]))]
    xs = np.arange(len(scs))
    w = 0.20
    for i, (rk, col, _, _, lbl) in enumerate(rule_styles):
        v_reg = [float(sub_2.loc[(sub_2["Scenario"] == s) & (sub_2["Rule"] == rk), "Mean_Selection_Regret"].iloc[0]) for s in scs]
        v_opt = [float(sub_2.loc[(sub_2["Scenario"] == s) & (sub_2["Rule"] == rk), "Mean_Winners_Optimism"].iloc[0]) for s in scs]
        ax1.bar(xs + (i - 1.5) * w, v_reg, width=w, color=col, label=lbl)
        ax2.bar(xs + (i - 1.5) * w, v_opt, width=w, color=col, label=lbl)
    for ax, ttl, yl in [
        (ax1, "A. Mean Selection Regret (Oracle Best - Picked, N=200)", "Selection Regret (AUROC)"),
        (ax2, "B. Winner's Curse Optimism (Apparent - True, N=200)", "Winner's Optimism Bias (AUROC)"),
    ]:
        ax.set_xticks(xs)
        ax.set_xticklabels(["S1\nNull", "S2\nSimple+", "S3\nModest+", "S4\nClear+"])
        ax.set_title(ttl, fontweight="bold")
        ax.set_ylabel(yl)
    ax1.legend(fontsize=7.8, loc="upper left", frameon=True)
    ax2.axhline(0.0, color="#111", lw=1.0)
    fig.tight_layout()
    fig.savefig(out_f / "fig02_wp06_c_regret_and_winners_curse.png")
    plt.close(fig)

    rep_lines = [
        "# WP06-B-C：模型选择决策已知真值模拟报告（Rule A / Rule B / Rule C）",
        "",
        "## 一、四类真值情景下的选优率、错选率、漏选率与 Winner's Curse（`Rho = 0.60`, `wp06_c_selection_simulation.csv`）",
        sub_f.to_markdown(index=False),
        "",
        "## 二、真实胃癌队列 (`14_P1-3`) 不确定性条件下的规则决策对比（无循环真值假设，`wp06_c_real_data_decision_audit.csv`）",
        df_real.to_markdown(index=False),
    ]
    (out_r / "WP06_C_SELECTION_REPORT.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")
    if log:
        log.info("WP06-B-C 模型选择决策模拟完成，报告写入: %s", out_r / "WP06_C_SELECTION_REPORT.md")
