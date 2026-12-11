from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def _fit_cv_oof(
    X_a: np.ndarray, X_b: np.ndarray, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]],
    w: np.ndarray | None, C: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 14_P1-3 weighted scaler + weighted L2-LR inside fixed 5-fold CV splits."""
    n = len(y)
    if w is None:
        w = np.ones(n, dtype=float)
    oof_a = np.full(n, np.nan, dtype=float)
    oof_b = np.full(n, np.nan, dtype=float)
    for tr, te in splits:
        wtr = w[tr]
        sw = float(wtr.sum())
        if sw <= 0 or len(np.unique(y[tr][wtr > 0])) < 2:
            continue
        for X, oof in [(X_a, oof_a), (X_b, oof_b)]:
            m = (X[tr] * wtr[:, None]).sum(axis=0) / sw
            v = ((X[tr] - m) ** 2 * wtr[:, None]).sum(axis=0) / sw
            s = np.sqrt(np.maximum(v, 1e-12))
            clf = LogisticRegression(C=C, solver="lbfgs", max_iter=300)
            clf.fit((X[tr] - m) / s, y[tr], sample_weight=wtr)
            oof[te] = clf.predict_proba((X[te] - m) / s)[:, 1]
    return oof_a, oof_b


def _fit_full_model(X: np.ndarray, y: np.ndarray, w: np.ndarray, C: float = 1.0) -> tuple[np.ndarray, np.ndarray, LogisticRegression]:
    sw = float(w.sum())
    m = (X * w[:, None]).sum(axis=0) / sw
    v = ((X - m) ** 2 * w[:, None]).sum(axis=0) / sw
    s = np.sqrt(np.maximum(v, 1e-12))
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=300)
    clf.fit((X - m) / s, y, sample_weight=w)
    return m, s, clf


_W_SHARED = np.array([
    [1.00, 0.40, -0.30, 0.10],
    [0.20, 0.90, 0.50, -0.20],
    [-0.10, 0.30, 0.85, 0.60],
], dtype=float)
_W_EXTRA = np.array([
    [1.00, -0.35],
    [-0.25, 0.95],
], dtype=float)


def generate_two_feature_cohort(
    n: int, prevalence: float, p_feat: int, snr_shared: float, extra_b: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Known-truth multivariate logistic DGP with fixed population projections so train/eval/test share P(X,Y)."""
    z_latent = rng.normal(size=(n, 3))
    shared_dim = _W_SHARED.shape[1]
    X_shared = z_latent @ _W_SHARED * 0.65 + rng.normal(scale=0.55, size=(n, shared_dim))
    noise_a = rng.normal(size=(n, p_feat - shared_dim))
    X_a = np.hstack([X_shared, noise_a])

    # Extra discriminative block for model B under alternative; pure noise under null
    z_extra = rng.normal(size=(n, 2))
    if extra_b > 0:
        X_extra = z_extra @ _W_EXTRA * 0.70 + rng.normal(scale=0.50, size=(n, 2))
        X_b = np.hstack([X_shared, X_extra, rng.normal(size=(n, p_feat - shared_dim - 2))])
    else:
        # Null condition: B gets independent uninformative noise in the extra dimensions
        X_b = np.hstack([X_shared, rng.normal(size=(n, p_feat - shared_dim))])

    logit_p = np.log(prevalence / (1.0 - prevalence)) + snr_shared * (z_latent[:, 0] + 0.7 * z_latent[:, 1])
    if extra_b > 0:
        logit_p = logit_p + extra_b * (z_extra[:, 0] - 0.6 * z_extra[:, 1])
    probs = 1.0 / (1.0 + np.exp(-logit_p))
    y = rng.binomial(1, probs)
    return X_a, X_b, y


def run_pilot_training_refit(cfg: dict[str, Any], seed: int, log) -> pd.DataFrame:
    """Small-scale pilot testing the 2x2 crossed decomposition (Train Fixed/Refit x Test Fixed/Resampled)."""
    rng = np.random.default_rng(seed)
    p_cfg = cfg["pilot_grid"]
    d_cfg = cfg["dgp"]
    n_sim = int(p_cfg["n_sim_pilot"])
    n_boot = int(p_cfg["n_boot_inner_pilot"])
    p_feat = int(d_cfg["n_features"])
    C_reg = float(d_cfg["C_reg"])
    folds = int(d_cfg["cv_folds"])
    n_pop_test = 1500

    rows = []
    for n_tr in p_cfg["n_train"]:
        for d_mode in p_cfg["delta_mode"]:
            extra_b = 0.0 if d_mode == "null_equal" else float(d_cfg["alt_extra_signal_b"])
            t0 = time.perf_counter()

            # Compute empirical population-level true delta_algorithm via Monte Carlo across n_sim draws
            true_deltas = []
            # 2x2 crossed inner SDs + P13 same-cohort multinomial refit SD
            sds = {k: [] for k in [
                "B_FixedTrain_BootTest_SD",
                "C_RefitTrain_FixedTest_SD",
                "D_RefitTrain_BootTest_SD",
                "P13_SameCohort_Multinomial_CV_SD",
            ]}
            covs = {k: [] for k in ["B_FixedTrain_BootTest", "D_RefitTrain_BootTest", "P13_SameCohort_CV"]}
            rejs = {k: [] for k in ["B_FixedTrain_BootTest", "D_RefitTrain_BootTest", "P13_SameCohort_CV"]}

            # Estimate asymptotic oracle target on large population sample
            X_ap, X_bp, y_p = generate_two_feature_cohort(6000, 0.5, p_feat, float(d_cfg["shared_signal_snr"]), extra_b, rng)
            ma, sa, clfa = _fit_full_model(X_ap, y_p, np.ones(len(y_p)), C=C_reg)
            mb, sb, clfb = _fit_full_model(X_bp, y_p, np.ones(len(y_p)), C=C_reg)
            oracle_delta = float(
                roc_auc_score(y_p, clfb.predict_proba((X_bp - mb) / sb)[:, 1])
                - roc_auc_score(y_p, clfa.predict_proba((X_ap - ma) / sa)[:, 1])
            )

            for _ in range(n_sim):
                X_tr_a, X_tr_b, y_tr = generate_two_feature_cohort(n_tr, 0.5, p_feat, float(d_cfg["shared_signal_snr"]), extra_b, rng)
                X_te_a, X_te_b, y_te = generate_two_feature_cohort(n_pop_test, 0.5, p_feat, float(d_cfg["shared_signal_snr"]), extra_b, rng)
                if len(np.unique(y_tr)) < 2:
                    continue

                # True trained difference on fixed independent test population
                m0a, s0a, c0a = _fit_full_model(X_tr_a, y_tr, np.ones(n_tr), C=C_reg)
                m0b, s0b, c0b = _fit_full_model(X_tr_b, y_tr, np.ones(n_tr), C=C_reg)
                p_te_a0 = c0a.predict_proba((X_te_a - m0a) / s0a)[:, 1]
                p_te_b0 = c0b.predict_proba((X_te_b - m0b) / s0b)[:, 1]
                d_true_i = float(roc_auc_score(y_te, p_te_b0) - roc_auc_score(y_te, p_te_a0))
                true_deltas.append(d_true_i)

                # Independent small held-out evaluation block of size n_tr (for Cell B / D realism)
                X_ev_a, X_ev_b, y_ev = generate_two_feature_cohort(n_tr, 0.5, p_feat, float(d_cfg["shared_signal_snr"]), extra_b, rng)
                p_ev_a0 = c0a.predict_proba((X_ev_a - m0a) / s0a)[:, 1]
                p_ev_b0 = c0b.predict_proba((X_ev_b - m0b) / s0b)[:, 1]

                # CV splits for P13 mimicry
                skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(rng.integers(0, 10**6)))
                splits = list(skf.split(X_tr_a, y_tr))

                dB, dC, dD, dP13 = [], [], [], []
                for _b in range(n_boot):
                    # Cell B: Fixed Train, Resampled Eval (target B-fix)
                    idx_e = rng.integers(0, n_tr, size=n_tr)
                    if len(np.unique(y_ev[idx_e])) == 2:
                        dB.append(roc_auc_score(y_ev[idx_e], p_ev_b0[idx_e]) - roc_auc_score(y_ev[idx_e], p_ev_a0[idx_e]))

                    # Cell C & D: Refit Train via Multinomial Weights
                    w_tr = rng.multinomial(n_tr, np.ones(n_tr) / n_tr).astype(float)
                    if w_tr.sum() > 0 and len(np.unique(y_tr[w_tr > 0])) == 2:
                        ma_r, sa_r, clfa_r = _fit_full_model(X_tr_a, y_tr, w_tr, C=C_reg)
                        mb_r, sb_r, clfb_r = _fit_full_model(X_tr_b, y_tr, w_tr, C=C_reg)
                        pa_ev = clfa_r.predict_proba((X_ev_a - ma_r) / sa_r)[:, 1]
                        pb_ev = clfb_r.predict_proba((X_ev_b - mb_r) / sb_r)[:, 1]
                        dC.append(roc_auc_score(y_ev, pb_ev) - roc_auc_score(y_ev, pa_ev))
                        if len(np.unique(y_ev[idx_e])) == 2:
                            dD.append(roc_auc_score(y_ev[idx_e], pb_ev[idx_e]) - roc_auc_score(y_ev[idx_e], pa_ev[idx_e]))

                        # Historical 14_P1-3 mimicry: same cohort CV weighted oof with same weights w_tr
                        oa, ob = _fit_cv_oof(X_tr_a, X_tr_b, y_tr, splits, w_tr, C=C_reg)
                        m_ok = np.isfinite(oa) & np.isfinite(ob) & (w_tr > 0)
                        if m_ok.sum() >= 10 and len(np.unique(y_tr[m_ok])) == 2:
                            dP13.append(
                                roc_auc_score(y_tr[m_ok], ob[m_ok], sample_weight=w_tr[m_ok])
                                - roc_auc_score(y_tr[m_ok], oa[m_ok], sample_weight=w_tr[m_ok])
                            )

                for arr, skey, ckey in [
                    (dB, "B_FixedTrain_BootTest_SD", "B_FixedTrain_BootTest"),
                    (dD, "D_RefitTrain_BootTest_SD", "D_RefitTrain_BootTest"),
                    (dP13, "P13_SameCohort_Multinomial_CV_SD", "P13_SameCohort_CV"),
                ]:
                    if len(arr) >= 15:
                        lo, hi = np.percentile(arr, [2.5, 97.5])
                        sds[skey].append(float(np.std(arr, ddof=1)))
                        target_val = 0.0 if d_mode == "null_equal" else d_true_i
                        covs[ckey].append(int(lo <= target_val <= hi))
                        rejs[ckey].append(int((lo > 0.0) or (hi < 0.0)))
                if len(dC) >= 15:
                    sds["C_RefitTrain_FixedTest_SD"].append(float(np.std(dC, ddof=1)))

            dt = time.perf_counter() - t0
            mean_true_d = float(np.mean(true_deltas)) if true_deltas else np.nan
            emp_true_alg_sd = float(np.std(true_deltas, ddof=1)) if len(true_deltas) > 1 else np.nan
            for design_cell, sd_key, cov_key in [
                ("B_FixedTrain_ResampTest", "B_FixedTrain_BootTest_SD", "B_FixedTrain_BootTest"),
                ("C_RefitTrain_FixedTest", "C_RefitTrain_FixedTest_SD", None),
                ("D_RefitTrain_ResampTest", "D_RefitTrain_BootTest_SD", "D_RefitTrain_BootTest"),
                ("Hist_14P13_SameCohort_CV", "P13_SameCohort_Multinomial_CV_SD", "P13_SameCohort_CV"),
            ]:
                rows.append({
                    "N_Train": n_tr,
                    "Scenario": d_mode,
                    "Oracle_Pop_Delta": round(oracle_delta, 4),
                    "Mean_Trained_Delta_True": round(mean_true_d, 4),
                    "True_Algorithm_TrainDraw_SD": round(emp_true_alg_sd, 4),
                    "Crossed_Cell": design_cell,
                    "Mean_Boot_SD": round(float(np.mean(sds[sd_key])), 4) if sds[sd_key] else np.nan,
                    "CI95_Coverage": round(float(np.mean(covs[cov_key])), 4) if cov_key and covs[cov_key] else np.nan,
                    "Reject_Rate_Alpha05": round(float(np.mean(rejs[cov_key])), 4) if cov_key and rejs[cov_key] else np.nan,
                    "Pilot_N_Sim": n_sim,
                    "Pilot_Wall_Sec": round(dt, 2),
                })
            log.info("  - Target B 试运行 n_tr=%d (%s) | true_alg_SD=%.4f | SD(B=%.4f, C=%.4f, D=%.4f, P13=%.4f) | cov(B=%.3f, D=%.3f, P13=%.3f) | t=%.1fs",
                     n_tr, d_mode, emp_true_alg_sd,
                     np.mean(sds["B_FixedTrain_BootTest_SD"]), np.mean(sds["C_RefitTrain_FixedTest_SD"]),
                     np.mean(sds["D_RefitTrain_BootTest_SD"]), np.mean(sds["P13_SameCohort_Multinomial_CV_SD"]),
                     np.mean(covs["B_FixedTrain_BootTest"]), np.mean(covs["D_RefitTrain_BootTest"]), np.mean(covs["P13_SameCohort_CV"]), dt)
    return pd.DataFrame(rows)
