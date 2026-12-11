"""Formal Target B algorithm-level crossed inference & 50,000-combination ANOVA simulation."""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm, rankdata

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from fast_logreg import fit_l2_logreg_newton, predict_proba_l2  # noqa: E402


def _wilson_ci(k: int, n: int, z: float = 1.95996398454) -> tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC with midrank tie handling."""
    m = int(y.sum())
    n = len(y)
    k = n - m
    if m == 0 or k == 0:
        return np.nan
    r = rankdata(s, method="average")
    return float((r[y == 1].sum() - 0.5 * m * (m + 1)) / (m * k))


def _fast_delong_pair(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray) -> dict[str, float]:
    """Exact paired DeLong CI & p-value for AUC(B) - AUC(A)."""
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    m, k = len(pos), len(neg)
    if m < 2 or k < 2:
        return {"auc_a": np.nan, "auc_b": np.nan, "delta": np.nan, "se": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan}
    sa_p, sa_n = s_a[pos], s_a[neg]
    sb_p, sb_n = s_b[pos], s_b[neg]
    M_A = (sa_p[:, None] > sa_n[None, :]).astype(float) + 0.5 * (sa_p[:, None] == sa_n[None, :])
    M_B = (sb_p[:, None] > sb_n[None, :]).astype(float) + 0.5 * (sb_p[:, None] == sb_n[None, :])
    v10_a, v01_a = M_A.mean(axis=1), M_A.mean(axis=0)
    v10_b, v01_b = M_B.mean(axis=1), M_B.mean(axis=0)
    auc_a = float(v10_a.mean())
    auc_b = float(v10_b.mean())
    delta = auc_b - auc_a
    S10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    S01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    S = S10 / m + S01 / k
    se = float(np.sqrt(max(S[0, 0] + S[1, 1] - 2.0 * S[0, 1], 0.0)))
    if se <= 1e-12:
        return {"auc_a": auc_a, "auc_b": auc_b, "delta": delta, "se": 0.0, "ci_lo": delta, "ci_hi": delta, "p": 1.0 if abs(delta) <= 1e-12 else 0.0}
    p = float(2.0 * norm.sf(abs(delta / se)))
    return {
        "auc_a": auc_a, "auc_b": auc_b, "delta": delta, "se": se,
        "ci_lo": float(delta - 1.95996398454 * se),
        "ci_hi": float(delta + 1.95996398454 * se),
        "p": p,
    }


def _gen_dataset(
    n: int, prev: float, corr_mode: str, delta_target: float, rng: np.random.Generator, asymmetric_complexity: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = rng.normal(size=(n, 3))
    w_s = np.array([[0.85, 0.25, -0.15, 0.10], [0.20, 0.80, 0.35, -0.15], [-0.10, 0.25, 0.75, 0.45]])

    if not asymmetric_complexity:
        eps_corr = rng.normal(size=(n, 4))
        eps_ind_a = rng.normal(size=(n, 4))
        eps_ind_b = rng.normal(size=(n, 4))
        if corr_mode == "high_0.9":
            x_a = np.hstack([z @ w_s + 0.55 * (np.sqrt(0.85) * eps_corr + np.sqrt(0.15) * eps_ind_a), rng.normal(size=(n, 4))])
            x_b_core = z @ w_s + 0.55 * (np.sqrt(0.85) * eps_corr + np.sqrt(0.15) * eps_ind_b)
        else:
            x_a = np.hstack([z @ w_s + 0.85 * eps_ind_a, rng.normal(size=(n, 4))])
            x_b_core = z @ w_s + 0.85 * eps_ind_b

        if delta_target == 0.0:
            x_b = np.hstack([x_b_core, rng.normal(size=(n, 4))])
            logit_p = np.log(prev / (1.0 - prev)) + 0.82 * (z[:, 0] + 0.65 * z[:, 1] - 0.35 * z[:, 2])
        else:
            z_ext = rng.normal(size=(n, 2))
            ext_gain = {0.03: 0.48, 0.06: 0.72, 0.10: 1.02}.get(round(delta_target, 2), 0.72)
            x_b = np.hstack([x_b_core, z_ext + rng.normal(scale=0.35, size=(n, 2)), rng.normal(size=(n, 2))])
            logit_p = np.log(prev / (1.0 - prev)) + 0.80 * (z[:, 0] + 0.65 * z[:, 1] - 0.35 * z[:, 2]) + ext_gain * (z_ext[:, 0] - 0.6 * z_ext[:, 1])
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit_p)))
        return x_a, x_b, y
    else:
        x_a = z @ w_s + rng.normal(scale=0.55, size=(n, 4))
        z_ext = rng.normal(size=(n, 2))
        ext_gain = 0.0 if delta_target == 0.0 else ({0.03: 0.55, 0.06: 0.82, 0.10: 1.15}.get(round(delta_target, 2), 0.82))
        x_extra_b = (z_ext + rng.normal(scale=0.35, size=(n, 2))) if ext_gain > 0 else rng.normal(size=(n, 2))
        x_b = np.hstack([x_a, x_extra_b, rng.normal(size=(n, 12))])
        logit_p = np.log(prev / (1.0 - prev)) + 0.80 * (z[:, 0] + 0.65 * z[:, 1] - 0.35 * z[:, 2]) + ext_gain * (z_ext[:, 0] - 0.6 * z_ext[:, 1])
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit_p)))
        return x_a, x_b, y


def _fit_std_logreg(X_tr: np.ndarray, y_tr: np.ndarray, w: np.ndarray | None = None, C: float = 1.0) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    if w is None:
        m = X_tr.mean(axis=0)
        s = np.maximum(X_tr.std(axis=0, ddof=0), 1e-6)
    else:
        sw = float(w.sum())
        m = (X_tr * w[:, None]).sum(axis=0) / sw
        v = ((X_tr - m) ** 2 * w[:, None]).sum(axis=0) / sw
        s = np.sqrt(np.maximum(v, 1e-12))
    Xs = (X_tr - m) / s
    b0, b = fit_l2_logreg_newton(Xs, y_tr, C=C, sample_weight=w)
    return m, s, b0, b


def _pred_std(X: np.ndarray, m: np.ndarray, s: np.ndarray, b0: float, b: np.ndarray) -> np.ndarray:
    return predict_proba_l2((X - m) / s, b0, b)


def _oracle_algorithm_truth(
    n_tr: int, prev: float, corr_mode: str, delta_target: float, asym: bool, seed: int, n_rep_tr: int = 400
) -> tuple[float, float, float]:
    """Estimate finite-sample true Delta_alg = E_{D_train}[AUC_pop(f_B) - AUC_pop(f_A)]."""
    rng = np.random.default_rng(seed)
    X_pa, X_pb, y_p = _gen_dataset(15000, prev, corr_mode, delta_target, rng, asymmetric_complexity=asym)
    deltas = []
    corrs = []
    for _ in range(n_rep_tr):
        X_a, X_b, y = _gen_dataset(n_tr, prev, corr_mode, delta_target, rng, asymmetric_complexity=asym)
        if len(np.unique(y)) < 2:
            continue
        ma, sa, b0a, ba = _fit_std_logreg(X_a, y)
        mb, sb, b0b, bb = _fit_std_logreg(X_b, y)
        pa = _pred_std(X_pa, ma, sa, b0a, ba)
        pb = _pred_std(X_pb, mb, sb, b0b, bb)
        deltas.append(_fast_auc(y_p, pb) - _fast_auc(y_p, pa))
        corrs.append(float(np.corrcoef(pa, pb)[0, 1]))
    true_d = 0.0 if (delta_target == 0.0 and not asym) else float(np.mean(deltas))
    return true_d, float(np.std(deltas, ddof=1)), float(np.mean(corrs))


def _worker_crossed_calib(task: tuple[int, float, str, float, bool, float, int, int, int]) -> list[dict[str, Any]]:
    """Run T0E1 (DeLong & BootTest), T1E0 (RefitTrain), and T1E1 (Joint RefitTrain + BootTest)."""
    n, prev, corr_mode, delta_target, asym, true_delta_alg, n_sim, n_boot, seed = task
    rng = np.random.default_rng(seed)
    X_fix_a, X_fix_b, y_fix = _gen_dataset(4000, prev, corr_mode, delta_target, rng, asymmetric_complexity=asym)
    methods = ["T0E1_DeLong_TestOnly", "T0E1_Boot_TestOnly", "T1E0_RefitTrain_FixedPop", "T1E1_Crossed_TrainBoot_TestBoot"]
    rec = {m: {"rej_true": 0, "cov": 0, "valid": 0, "width": 0.0, "se_sum": 0.0} for m in methods}

    t0 = time.perf_counter()
    for _ in range(n_sim):
        X_tr_a, X_tr_b, y_tr = _gen_dataset(n, prev, corr_mode, delta_target, rng, asymmetric_complexity=asym)
        X_te_a, X_te_b, y_te = _gen_dataset(n, prev, corr_mode, delta_target, rng, asymmetric_complexity=asym)
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            continue

        ma, sa, b0a, ba = _fit_std_logreg(X_tr_a, y_tr)
        mb, sb, b0b, bb = _fit_std_logreg(X_tr_b, y_tr)
        p_te_a = _pred_std(X_te_a, ma, sa, b0a, ba)
        p_te_b = _pred_std(X_te_b, mb, sb, b0b, bb)

        dl = _fast_delong_pair(y_te, p_te_a, p_te_b)
        if np.isfinite(dl["p"]):
            rec["T0E1_DeLong_TestOnly"]["valid"] += 1
            rec["T0E1_DeLong_TestOnly"]["rej_true"] += int(dl["p"] < 0.05)
            rec["T0E1_DeLong_TestOnly"]["cov"] += int(dl["ci_lo"] <= true_delta_alg <= dl["ci_hi"])
            rec["T0E1_DeLong_TestOnly"]["width"] += float(dl["ci_hi"] - dl["ci_lo"])
            rec["T0E1_DeLong_TestOnly"]["se_sum"] += dl["se"]

        pos_t = np.flatnonzero(y_te == 1)
        neg_t = np.flatnonzero(y_te == 0)
        mt, kt = len(pos_t), len(neg_t)
        M_A = (p_te_a[pos_t, None] > p_te_a[neg_t][None, :]).astype(float) + 0.5 * (p_te_a[pos_t, None] == p_te_a[neg_t][None, :])
        M_B = (p_te_b[pos_t, None] > p_te_b[neg_t][None, :]).astype(float) + 0.5 * (p_te_b[pos_t, None] == p_te_b[neg_t][None, :])
        M_d = M_B - M_A
        w_pt = rng.multinomial(mt, np.full(mt, 1.0 / mt), size=n_boot).astype(float)
        w_nt = rng.multinomial(kt, np.full(kt, 1.0 / kt), size=n_boot).astype(float)
        d_t0e1 = np.sum((w_pt @ M_d) * w_nt, axis=1) / float(mt * kt)
        lo_b, hi_b = np.percentile(d_t0e1, [2.5, 97.5])
        rec["T0E1_Boot_TestOnly"]["valid"] += 1
        rec["T0E1_Boot_TestOnly"]["rej_true"] += int((lo_b > 0.0) or (hi_b < 0.0))
        rec["T0E1_Boot_TestOnly"]["cov"] += int(lo_b <= true_delta_alg <= hi_b)
        rec["T0E1_Boot_TestOnly"]["width"] += float(hi_b - lo_b)
        rec["T0E1_Boot_TestOnly"]["se_sum"] += float(np.std(d_t0e1, ddof=1))

        d_t1e0, d_t1e1 = [], []
        pos_tr = np.flatnonzero(y_tr == 1)
        neg_tr = np.flatnonzero(y_tr == 0)
        for _b in range(n_boot):
            w_tr = np.zeros(n, dtype=float)
            ip = rng.choice(pos_tr, size=len(pos_tr), replace=True)
            ineg = rng.choice(neg_tr, size=len(neg_tr), replace=True)
            np.add.at(w_tr, ip, 1.0)
            np.add.at(w_tr, ineg, 1.0)

            ma_r, sa_r, b0a_r, ba_r = _fit_std_logreg(X_tr_a, y_tr, w=w_tr)
            mb_r, sb_r, b0b_r, bb_r = _fit_std_logreg(X_tr_b, y_tr, w=w_tr)

            pf_a = _pred_std(X_fix_a, ma_r, sa_r, b0a_r, ba_r)
            pf_b = _pred_std(X_fix_b, mb_r, sb_r, b0b_r, bb_r)
            d_t1e0.append(_fast_auc(y_fix, pf_b) - _fast_auc(y_fix, pf_a))

            pt_a = _pred_std(X_te_a, ma_r, sa_r, b0a_r, ba_r)
            pt_b = _pred_std(X_te_b, mb_r, sb_r, b0b_r, bb_r)
            idx_te_b = np.concatenate([
                rng.choice(pos_t, size=mt, replace=True),
                rng.choice(neg_t, size=kt, replace=True),
            ])
            d_t1e1.append(_fast_auc(y_te[idx_te_b], pt_b[idx_te_b]) - _fast_auc(y_te[idx_te_b], pt_a[idx_te_b]))

        for key, arr in [("T1E0_RefitTrain_FixedPop", d_t1e0), ("T1E1_Crossed_TrainBoot_TestBoot", d_t1e1)]:
            a_np = np.asarray(arr, dtype=float)
            lo_k, hi_k = np.percentile(a_np, [2.5, 97.5])
            rec[key]["valid"] += 1
            rec[key]["rej_true"] += int((lo_k > 0.0) or (hi_k < 0.0))
            rec[key]["cov"] += int(lo_k <= true_delta_alg <= hi_k)
            rec[key]["width"] += float(hi_k - lo_k)
            rec[key]["se_sum"] += float(np.std(a_np, ddof=1))

    dt = time.perf_counter() - t0
    out = []
    for mth, d in rec.items():
        nv = d["valid"]
        rr = d["rej_true"] / nv if nv else np.nan
        cr = d["cov"] / nv if nv else np.nan
        rlo, rhi = _wilson_ci(d["rej_true"], nv)
        clo, chi = _wilson_ci(d["cov"], nv)
        out.append({
            "N": n,
            "Prevalence": prev,
            "Corr_Mode": corr_mode,
            "Delta_Target": delta_target,
            "Delta_Definition": "AUC_B_minus_AUC_A",
            "Asym_Complexity": asym,
            "True_Delta_Alg": round(true_delta_alg, 5),
            "Method": mth,
            "N_Sim": n_sim,
            "N_Valid": nv,
            "Reject_Rate_Alpha05": round(rr, 4),
            "Reject_MC_CI95": f"[{rlo:.4f}, {rhi:.4f}]",
            "Alg_CI95_Coverage": round(cr, 4),
            "Cov_MC_CI95": f"[{clo:.4f}, {chi:.4f}]",
            "Mean_CI95_Width": round(d["width"] / nv, 4) if nv else np.nan,
            "Mean_Est_SE": round(d["se_sum"] / nv, 4) if nv else np.nan,
            "Wall_Sec": round(dt, 2),
        })
    return out


def _two_way_crossed_anova(mat: np.ndarray) -> dict[str, float]:
    R, S = mat.shape
    grand = float(mat.mean())
    row_means = mat.mean(axis=1, keepdims=True)
    col_means = mat.mean(axis=0, keepdims=True)
    ss_train = float(S * np.sum((row_means - grand) ** 2))
    ss_test = float(R * np.sum((col_means - grand) ** 2))
    ss_int = float(np.sum((mat - row_means - col_means + grand) ** 2))

    ms_train = ss_train / max(R - 1, 1)
    ms_test = ss_test / max(S - 1, 1)
    ms_int = ss_int / max((R - 1) * (S - 1), 1)
    v_int = ms_int
    v_train = max(0.0, (ms_train - ms_int) / S)
    v_test = max(0.0, (ms_test - ms_int) / R)
    v_tot = v_train + v_test + v_int

    return {
        "R_trains": R, "S_tests": S, "Mean": grand,
        "Var_Total": v_tot, "SD_Total": float(np.sqrt(v_tot)),
        "Var_Train": v_train, "SD_Train": float(np.sqrt(v_train)),
        "Var_Test": v_test, "SD_Test": float(np.sqrt(v_test)),
        "Var_Int_Resid": v_int, "SD_Int_Resid": float(np.sqrt(v_int)),
        "Pct_Train": 100.0 * v_train / v_tot if v_tot > 0 else 0.0,
        "Pct_Test": 100.0 * v_test / v_tot if v_tot > 0 else 0.0,
        "Pct_Int_Resid": 100.0 * v_int / v_tot if v_tot > 0 else 0.0,
    }


def run_crossed_anova(seed: int, r_trains: int = 500, s_tests: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    scenarios = [
        ("S1_N100_Asym_Null", 100, 0.5, "mod_0.6", 0.0, True),
        ("S2_N200_Asym_Null", 200, 0.5, "mod_0.6", 0.0, True),
        ("S3_N200_Asym_Alt06", 200, 0.5, "mod_0.6", 0.06, True),
        ("S4_N600_Asym_Alt06", 600, 0.5, "mod_0.6", 0.06, True),
    ]
    rows = []
    for s_name, n, prev, cmode, dtarg, asym in scenarios:
        t0 = time.perf_counter()
        fits_a, fits_b = [], []
        for _ in range(r_trains):
            Xa, Xb, y = _gen_dataset(n, prev, cmode, dtarg, rng, asymmetric_complexity=asym)
            fits_a.append(_fit_std_logreg(Xa, y))
            fits_b.append(_fit_std_logreg(Xb, y))

        tests = [_gen_dataset(n, prev, cmode, dtarg, rng, asymmetric_complexity=asym) for _ in range(s_tests)]
        auc_a_mat = np.empty((r_trains, s_tests), dtype=float)
        auc_b_mat = np.empty((r_trains, s_tests), dtype=float)
        for s_idx, (Xa_t, Xb_t, y_t) in enumerate(tests):
            pos = y_t == 1
            neg = ~pos
            for r_idx in range(r_trains):
                ma, sa, b0a, ba = fits_a[r_idx]
                mb, sb, b0b, bb = fits_b[r_idx]
                pa = _pred_std(Xa_t, ma, sa, b0a, ba)
                pb = _pred_std(Xb_t, mb, sb, b0b, bb)
                auc_a_mat[r_idx, s_idx] = float(((pa[pos, None] > pa[neg][None, :]) + 0.5 * (pa[pos, None] == pa[neg][None, :])).mean())
                auc_b_mat[r_idx, s_idx] = float(((pb[pos, None] > pb[neg][None, :]) + 0.5 * (pb[pos, None] == pb[neg][None, :])).mean())

        delta_mat = auc_b_mat - auc_a_mat
        for target_lbl, mat in [("Simple_ModelA_p4", auc_a_mat), ("Complex_ModelB_p18", auc_b_mat), ("Pairwise_Delta_BminusA", delta_mat)]:
            dec = _two_way_crossed_anova(mat)
            rows.append({
                "Scenario": s_name,
                "N": n,
                "Delta_Target": dtarg,
                "Delta_Definition": "AUC_B_minus_AUC_A",
                "Target_Metric": target_lbl,
                **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in dec.items()},
                "Wall_Sec": round(time.perf_counter() - t0, 2),
            })
    return pd.DataFrame(rows)


def run_target_b(cfg_path: Path, out_dir: Path, mode: str = "quick") -> dict[str, pd.DataFrame]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_base = int(cfg["target_b_training_refit"]["seed"])
    max_workers = 1 if mode == "quick" else min(20, max(4, (os.cpu_count() or 8) - 4))

    if mode == "quick":
        grid_defs = [(200, 0.5, "mod_0.6", 0.0, False, 20)]
        n_boot = 25
        n_rep_oracle = 50
        r_trains, s_tests = 25, 15
    else:
        grid_defs = []
        for n in [100, 200, 400, 600]:
            for prev in [0.3, 0.5]:
                for cmode in ["mod_0.6", "high_0.9"]:
                    grid_defs.append((n, prev, cmode, 0.0, False, 5000))
                    if prev == 0.5:
                        for dtarg in [0.03, 0.06, 0.10]:
                            grid_defs.append((n, prev, cmode, dtarg, False, 2000))
        for n in [100, 200, 400, 600]:
            grid_defs.append((n, 0.5, "mod_0.6", 0.0, True, 2000))
            grid_defs.append((n, 0.5, "mod_0.6", 0.06, True, 2000))
        n_boot = 60
        n_rep_oracle = 250
        r_trains, s_tests = 500, 100

    tasks, oracle_rows = [], []
    for idx, (n, prev, cmode, dtarg, asym, nsim) in enumerate(grid_defs):
        t_d, t_sd, mean_r = _oracle_algorithm_truth(n, prev, cmode, dtarg, asym, seed_base + idx, n_rep_tr=n_rep_oracle)
        oracle_rows.append({
            "N": n, "Prev": prev, "Corr_Mode": cmode, "Delta_Target": dtarg, "Asym": asym,
            "Delta_Definition": "AUC_B_minus_AUC_A",
            "True_Delta_Alg": round(t_d, 5), "True_TrainDraw_SD": round(t_sd, 5), "Mean_Score_Corr": round(mean_r, 4),
        })
        tasks.append((n, prev, cmode, dtarg, asym, t_d, nsim, n_boot, seed_base + 5000 + idx))

    df_oracle = pd.DataFrame(oracle_rows)
    df_oracle.to_csv(out_dir / "wp06_bb_oracle_truth.csv", index=False, encoding="utf-8-sig")

    calib_rows = []
    if max_workers == 1 or len(tasks) <= 2:
        for t in tasks:
            calib_rows.extend(_worker_crossed_calib(t))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for fut in as_completed([ex.submit(_worker_crossed_calib, t) for t in tasks]):
                calib_rows.extend(fut.result())

    df_bb = pd.DataFrame(calib_rows).sort_values(["Asym_Complexity", "N", "Prevalence", "Corr_Mode", "Delta_Target", "Method"]).reset_index(drop=True)
    df_bb.to_csv(out_dir / "bootstrap_component_comparison.csv", index=False, encoding="utf-8-sig")

    df_anova = run_crossed_anova(seed_base + 9999, r_trains=r_trains, s_tests=s_tests)
    anova_fname = "crossed_variance_anova_50k.csv" if mode == "formal" else "crossed_variance_anova_quick.csv"
    df_anova.to_csv(out_dir / anova_fname, index=False, encoding="utf-8-sig")
    return {"oracle": df_oracle, "calib": df_bb, "anova": df_anova}


def main() -> None:
    parser = argparse.ArgumentParser(description="Formal Target B crossed calibration and 50,000-combination ANOVA.")
    parser.add_argument("--mode", choices=["quick", "formal"], default="quick")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "simulation_config.yaml")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "target_b")
    args = parser.parse_args()
    res = run_target_b(args.config, args.out_dir, mode=args.mode)
    print(f"Target B ({args.mode}) complete: calib={len(res['calib'])} rows, anova={len(res['anova'])} rows -> {args.out_dir}")


if __name__ == "__main__":
    main()
