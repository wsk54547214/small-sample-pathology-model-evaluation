"""Exact nested 5x3 stratified CV learning-curve evaluation module (real cohorts require institutional access)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

C_GRID_DEFAULT = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]


def delong_single_ci(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    pos = p[y == 1]
    neg = p[y == 0]
    m, k = len(pos), len(neg)
    if m < 2 or k < 2:
        return np.nan, np.nan
    M = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :])
    v10 = M.mean(axis=1)
    v01 = M.mean(axis=0)
    se = float(np.sqrt(max(np.var(v10, ddof=1) / m + np.var(v01, ddof=1) / k, 0.0)))
    return float(v10.mean()), float(2.0 * 1.959964 * se)


def delong_pair_p(y: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> float:
    pos = y == 1
    neg = ~pos
    m, k = int(pos.sum()), int(neg.sum())
    if m < 2 or k < 2:
        return 1.0
    MA = (pa[pos, None] > pa[neg][None, :]).astype(float) + 0.5 * (pa[pos, None] == pa[neg][None, :])
    MB = (pb[pos, None] > pb[neg][None, :]).astype(float) + 0.5 * (pb[pos, None] == pb[neg][None, :])
    v10_a, v01_a = MA.mean(axis=1), MA.mean(axis=0)
    v10_b, v01_b = MB.mean(axis=1), MB.mean(axis=0)
    delta = float(v10_b.mean() - v10_a.mean())  # Model B - Model A
    S = np.cov(np.vstack([v10_a, v10_b]), ddof=1) / m + np.cov(np.vstack([v01_a, v01_b]), ddof=1) / k
    se = float(np.sqrt(max(S[0, 0] + S[1, 1] - 2.0 * S[0, 1], 1e-12)))
    return float(2.0 * norm.sf(abs(delta / se)))


def evaluate_nested_c_learning_curve_cell(
    ep: str,
    n_sub: int,
    feats_by_enc: dict[str, np.ndarray],
    y_full: np.ndarray,
    encs: list[str],
    n_evals: int = 200,
    c_grid: list[float] | None = None,
    seed: int = 20261123,
    kendall_step: int | None = None,
) -> dict[str, Any]:
    """Run outer 5-fold stratified CV with inner 3-fold log-loss C tuning across `n_evals` repeats.

    Notes matching the formal manuscript analysis (Table S2):
    - In the formal five-endpoint run, patients were sorted by patient_id and evaluated with
      size-indexed seeds `20261123 + 100 * i` for i = 0..4 across [50, 75, 100, 150, N_max],
      so the full-cohort N_max run used seed `20261523`.
    - Pairwise Kendall's tau uses stepped pairs j = i + 1, i + 1 + step, ... where
      step = max(1, n_evals // 40) by default (giving 4,060 of 19,900 pairs at n_evals = 200).
    """
    if c_grid is None:
        c_grid = C_GRID_DEFAULT
    rng = np.random.default_rng(seed)
    N_tot = len(y_full)
    aucs = {e: np.empty(n_evals, dtype=float) for e in encs}
    ci_widths = {e: np.empty(n_evals, dtype=float) for e in encs}
    ranks = np.empty((n_evals, len(encs)), dtype=float)
    top_winners: list[str] = []
    gap_top1_top2 = np.empty(n_evals, dtype=float)
    p_top_vs_bot = np.empty(n_evals, dtype=float)

    for s_idx in range(n_evals):
        if n_sub >= N_tot:
            idx_sub = np.arange(N_tot)
            n_eff = N_tot
        else:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=n_sub, random_state=int(rng.integers(0, 10**7)))
            idx_sub, _ = next(sss.split(np.zeros(N_tot), y_full))
            n_eff = n_sub

        y_sub = y_full[idx_sub]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + s_idx)
        folds = list(skf.split(np.zeros(n_eff), y_sub))

        oof_sub = {}
        auc_sub = {}
        for e in encs:
            X_sub = feats_by_enc[e][idx_sub]
            oof = np.zeros(n_eff, dtype=float)
            for f_i, (tr, te) in enumerate(folds):
                in_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + s_idx * 10 + f_i)
                best_C = 1.0
                best_ll = np.inf
                for c_val in c_grid:
                    losses = []
                    for itr, iva in in_skf.split(np.zeros(len(tr)), y_sub[tr]):
                        sc_in = StandardScaler().fit(X_sub[tr][itr])
                        clf_in = LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=1000)
                        clf_in.fit(sc_in.transform(X_sub[tr][itr]), y_sub[tr][itr])
                        pv = np.clip(clf_in.predict_proba(sc_in.transform(X_sub[tr][iva]))[:, 1], 1e-6, 1.0 - 1e-6)
                        losses.append(float(log_loss(y_sub[tr][iva], pv, labels=[0, 1])))
                    ml = float(np.mean(losses))
                    if ml < best_ll:
                        best_ll = ml
                        best_C = float(c_val)
                sc_out = StandardScaler().fit(X_sub[tr])
                clf = LogisticRegression(C=best_C, solver="lbfgs", max_iter=1500)
                clf.fit(sc_out.transform(X_sub[tr]), y_sub[tr])
                oof[te] = clf.predict_proba(sc_out.transform(X_sub[te]))[:, 1]
            a, w_ci = delong_single_ci(y_sub, oof)
            aucs[e][s_idx] = a
            ci_widths[e][s_idx] = w_ci
            oof_sub[e] = oof
            auc_sub[e] = a

        ordered = sorted(encs, key=lambda x: auc_sub[x], reverse=True)
        top_winners.append(ordered[0])
        ranks[s_idx] = [ordered.index(e) + 1 for e in encs]
        gap_top1_top2[s_idx] = auc_sub[ordered[0]] - auc_sub[ordered[1]]
        p_top_vs_bot[s_idx] = float(delong_pair_p(y_sub, oof_sub[ordered[0]], oof_sub[ordered[-1]]) < 0.05)

    taus = []
    step_j = max(1, n_evals // 40) if kendall_step is None else max(1, int(kendall_step))
    for i in range(n_evals):
        for j in range(i + 1, n_evals, step_j):
            tv, _ = kendalltau(ranks[i], ranks[j])
            if np.isfinite(tv):
                taus.append(float(tv))

    vc = pd.Series(top_winners).value_counts()
    modal_top1_freq = float(vc.iloc[0] / n_evals)
    mean_by_e = sorted(encs, key=lambda x: float(aucs[x].mean()), reverse=True)
    e1, e2 = mean_by_e[0], mean_by_e[1]
    all_ci_w = np.vstack([ci_widths[e] for e in encs]).mean(axis=0)
    return {
        "Endpoint": ep,
        "Sample_Size_n": min(n_sub, N_tot),
        "Max_Available_N": N_tot,
        "Evaluations_Per_Cell": n_evals,
        "Perturbation_Mechanism": "Stratified Subsample (Patient Pool Changes)" if n_sub < N_tot else "Fixed Patients (CV Split Seeds Only)",
        "Mean_All4_CI95_Width": round(float(all_ci_w.mean()), 4),
        "Most_Frequent_Top1_Encoder": str(vc.index[0]),
        "Top1_Selection_Frequency_Pct": round(100.0 * modal_top1_freq, 1),
        "Mean_Pairwise_Kendall_Tau": round(float(np.mean(taus)), 4) if taus else np.nan,
        "Kendall_Tau_Pair_Count": len(taus),
        "Mean_AUROC_Leader_Encoder": e1,
        "Mean_AUROC_RunnerUp_Encoder": e2,
        "Mean_Leader_vs_RunnerUp_Paired_Delta": round(float((aucs[e1] - aucs[e2]).mean()), 4),
        "Mean_Observed_Top1_Minus_Top2_Gap": round(float(gap_top1_top2.mean()), 4),
        "Top_vs_Bottom_DeLong_p05_Rate_Pct": round(100.0 * float(p_top_vs_bot.mean()), 1),
    }
