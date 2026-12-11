"""Formal Target A fixed-score calibration and correlated multiplicity simulation."""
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
from scipy.stats import norm

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from fast_logreg import run_deterministic_unit_tests  # noqa: E402
from inference_methods import auc_batch_sorted, evaluate_fixed_pair_fast  # noqa: E402


def _wilson_ci(k: int, n: int, z: float = 1.95996398454) -> tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _adjust_holm(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    run_max = 0.0
    for r, idx in enumerate(order):
        val = (m - r) * pvals[idx]
        run_max = max(run_max, val)
        adj[idx] = min(1.0, run_max)
    return adj


def _adjust_bh(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)[::-1]
    adj = np.empty(m, dtype=float)
    run_min = 1.0
    for r_rev, idx in enumerate(order):
        rank = m - r_rev
        val = (m / rank) * pvals[idx]
        run_min = min(run_min, val)
        adj[idx] = min(1.0, run_min)
    return adj


def _binormal_d(auc: float) -> float:
    return float(np.sqrt(2.0) * norm.ppf(np.clip(auc, 1e-6, 1.0 - 1e-6)))


def run_synthetic_prechecks(cfg: dict[str, Any], out_dir: Path, n_pop: int = 200_000) -> pd.DataFrame:
    """Verify Target A binormal DGP accuracy and damped-Newton L2-LR solver parity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(cfg["target_a_fixed_scores"]["seed"]))
    dgp_rows = []
    for prev in [0.3, 0.5]:
        for auc_a in [0.65, 0.75]:
            for delta in [0.0, 0.03, 0.06, 0.10]:
                for rho in [0.3, 0.6, 0.9]:
                    n_pos = int(round(n_pop * prev))
                    y = np.zeros(n_pop, dtype=int)
                    y[:n_pos] = 1
                    z = rng.normal(size=n_pop)
                    e = rng.normal(size=n_pop)
                    d_a = _binormal_d(auc_a)
                    d_b = _binormal_d(auc_a - delta)
                    s_a = z + d_a * y
                    s_b = rho * z + np.sqrt(max(1.0 - rho * rho, 0.0)) * e + d_b * y
                    emp_a = float(auc_batch_sorted(y[None, :], s_a[None, :])[0])
                    emp_b = float(auc_batch_sorted(y[None, :], s_b[None, :])[0])
                    emp_d = emp_a - emp_b
                    r_neg = float(np.corrcoef(s_a[y == 0], s_b[y == 0])[0, 1])
                    r_pos = float(np.corrcoef(s_a[y == 1], s_b[y == 1])[0, 1])
                    max_err = max(
                        abs(emp_a - auc_a),
                        abs(emp_b - (auc_a - delta)),
                        abs(emp_d - delta),
                        abs(r_neg - rho),
                        abs(r_pos - rho),
                    )
                    dgp_rows.append({
                        "Prevalence": prev,
                        "AUC_A_Nominal": auc_a,
                        "Delta_Nominal": delta,
                        "Delta_Definition": "AUC_A_minus_AUC_B",
                        "Rho_Nominal": rho,
                        "Pop_N": n_pop,
                        "AUC_A_Empirical": round(emp_a, 5),
                        "AUC_B_Empirical": round(emp_b, 5),
                        "Delta_Empirical": round(emp_d, 5),
                        "Corr_Control_Y0": round(r_neg, 4),
                        "Corr_Case_Y1": round(r_pos, 4),
                        "Max_Abs_Error": round(max_err, 5),
                        "Pass": bool(max_err < 0.02 if n_pop < 50_000 else max_err < 0.01),
                    })
    df_dgp = pd.DataFrame(dgp_rows)
    df_dgp.to_csv(out_dir / "wp06_ba_dgp_truth_audit.csv", index=False, encoding="utf-8-sig")
    ut = run_deterministic_unit_tests()
    pd.DataFrame([ut]).to_csv(out_dir / "wp06_bb_logreg_unit_test.csv", index=False, encoding="utf-8-sig")
    if not bool(ut["parity_pass"]):
        raise RuntimeError(f"Deterministic Newton L2-LR unit test failed: {ut}")
    return df_dgp


def _worker_sim_cell(task: tuple[int, float, float, float, float, int, int, int]) -> list[dict[str, Any]]:
    n, prev, auc_a, delta, rho, n_sim, n_boot, seed = task
    rng = np.random.default_rng(seed)
    n_pos = max(min(int(round(n * prev)), n - 5), 5)
    d_a = _binormal_d(auc_a)
    d_b = _binormal_d(auc_a - delta)
    sqrt_1mr2 = np.sqrt(max(1.0 - rho * rho, 0.0))

    methods = ["Paired_DeLong", "Boot_Simple", "Boot_Stratified", "Legacy_LatentRho"]
    rec = {m: {"rej": 0, "cov": 0, "valid": 0, "nan": 0, "width_sum": 0.0} for m in methods}

    t0 = time.perf_counter()
    for _ in range(n_sim):
        y = np.zeros(n, dtype=int)
        y[:n_pos] = 1
        rng.shuffle(y)
        z = rng.normal(size=n)
        e = rng.normal(size=n)
        s_a = z + d_a * y
        s_b = rho * z + sqrt_1mr2 * e + d_b * y

        res_all = evaluate_fixed_pair_fast(y, s_a, s_b, n_boot=n_boot, rng=rng, rho_legacy=rho, contrast="A_minus_B")
        for key in methods:
            res = res_all[key]
            lo, hi, pv = float(res["ci_lo"]), float(res["ci_hi"]), float(res["p"])
            if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(pv)):
                rec[key]["nan"] += 1
                continue
            rec[key]["valid"] += 1
            rec[key]["rej"] += int(float(res["rej_ci"]) == 1.0)
            rec[key]["cov"] += int(lo <= delta <= hi)
            rec[key]["width_sum"] += float(hi - lo)

    dt = time.perf_counter() - t0
    out = []
    for mname, d in rec.items():
        nv = d["valid"]
        rr = d["rej"] / nv if nv else np.nan
        cr = d["cov"] / nv if nv else np.nan
        r_lo, r_hi = _wilson_ci(d["rej"], nv)
        c_lo, c_hi = _wilson_ci(d["cov"], nv)
        out.append({
            "N": n,
            "Prevalence": prev,
            "AUC_A": auc_a,
            "Delta_True": delta,
            "Delta_Definition": "AUC_A_minus_AUC_B",
            "Rho": rho,
            "Method": mname,
            "N_Sim": n_sim,
            "N_Valid": nv,
            "NaN_Count": d["nan"],
            "Reject_Rate": round(rr, 4),
            "Reject_MC_CI95_Lo": round(r_lo, 4),
            "Reject_MC_CI95_Hi": round(r_hi, 4),
            "CI95_Coverage": round(cr, 4),
            "Cov_MC_CI95_Lo": round(c_lo, 4),
            "Cov_MC_CI95_Hi": round(c_hi, 4),
            "Mean_CI95_Width": round(d["width_sum"] / nv, 4) if nv else np.nan,
            "Wall_Sec": round(dt, 2),
        })
    return out


def _worker_mult_rep(task: tuple[int, int, float, str, int, int, int]) -> list[dict[str, Any]]:
    n, m_fam, rho_mod, scenario_mode, n_sim, n_boot, seed = task
    rng = np.random.default_rng(seed)
    n_pos = n // 2
    auc_base = 0.75
    d_base = _binormal_d(auc_base)
    d_alt = _binormal_d(auc_base - 0.06)

    if scenario_mode == "global_null":
        is_alt = np.zeros(m_fam, dtype=bool)
    else:
        n_true = 1 if m_fam <= 6 else 6
        is_alt = np.zeros(m_fam, dtype=bool)
        is_alt[:n_true] = True

    methods = ["Paired_DeLong", "Boot_Stratified", "Legacy_LatentRho"]
    stats = {
        (mth, adj): {"any_fp": 0, "fdp_sum": 0.0, "tp_rate_sum": 0.0, "rej_frac_sum": 0.0}
        for mth in methods
        for adj in ["Uncorrected", "Holm", "BH"]
    }

    for _ in range(n_sim):
        p_raw = {mth: np.empty(m_fam, dtype=float) for mth in methods}
        if m_fam == 1:
            y = np.zeros(n, dtype=int)
            y[:n_pos] = 1
            rng.shuffle(y)
            z = rng.normal(size=n)
            e = rng.normal(size=n)
            sa = z + d_base * y
            d_b = d_alt if is_alt[0] else d_base
            sb = rho_mod * z + np.sqrt(max(1.0 - rho_mod ** 2, 0.0)) * e + d_b * y
            dl_fast = evaluate_fixed_pair_fast(y, sa, sb, n_boot=n_boot, rng=rng, rho_legacy=rho_mod, contrast="A_minus_B")
            for mth in methods:
                p_raw[mth][0] = float(dl_fast[mth]["p"])
        else:
            n_eps = 1 if m_fam == 6 else 5
            z_shared_cohort = rng.normal(size=n)
            y_base = np.zeros(n, dtype=int)
            y_base[:n_pos] = 1
            comp_idx = 0
            pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
            for _ep in range(n_eps):
                y_ep = y_base.copy()
                rng.shuffle(y_ep)
                z_ep = np.sqrt(0.35) * z_shared_cohort + np.sqrt(0.65) * rng.normal(size=n)
                sqrt_r = np.sqrt(rho_mod)
                sqrt_1mr = np.sqrt(max(1.0 - rho_mod, 0.0))
                eps_m = rng.normal(size=(4, n))
                lat_m = sqrt_r * z_ep[None, :] + sqrt_1mr * eps_m
                scores = [lat_m[j] + d_base * y_ep for j in range(4)]
                for a_i, b_i in pairs:
                    sb_use = (lat_m[b_i] + d_alt * y_ep) if is_alt[comp_idx] else scores[b_i]
                    res_p = evaluate_fixed_pair_fast(y_ep, scores[a_i], sb_use, n_boot=n_boot, rng=rng, rho_legacy=rho_mod, contrast="A_minus_B")
                    for mth in methods:
                        p_raw[mth][comp_idx] = float(res_p[mth]["p"])
                    comp_idx += 1

        for mth in methods:
            pr = np.nan_to_num(p_raw[mth], nan=1.0)
            for adj_name, p_adj in [("Uncorrected", pr), ("Holm", _adjust_holm(pr)), ("BH", _adjust_bh(pr))]:
                rej = p_adj < 0.05
                n_rej = int(rej.sum())
                n_fp = int((rej & (~is_alt)).sum())
                n_tp = int((rej & is_alt).sum())
                stats[(mth, adj_name)]["any_fp"] += int(n_fp >= 1)
                stats[(mth, adj_name)]["fdp_sum"] += (n_fp / n_rej) if n_rej > 0 else 0.0
                stats[(mth, adj_name)]["rej_frac_sum"] += n_rej / m_fam
                if is_alt.any():
                    stats[(mth, adj_name)]["tp_rate_sum"] += n_tp / int(is_alt.sum())

    rows = []
    for (mth, adj_name), d in stats.items():
        fw_lo, fw_hi = _wilson_ci(d["any_fp"], n_sim)
        rows.append({
            "N": n,
            "Family_Size_m": m_fam,
            "WithinClass_Rho": rho_mod,
            "Scenario": scenario_mode,
            "Method": mth,
            "Multiplicity_Procedure": adj_name,
            "N_Sim": n_sim,
            "FWER": round(d["any_fp"] / n_sim, 4),
            "FWER_MC_CI95": f"[{fw_lo:.4f}, {fw_hi:.4f}]",
            "Empirical_FDR": round(d["fdp_sum"] / n_sim, 4),
            "True_Discovery_Power": round(d["tp_rate_sum"] / n_sim, 4) if is_alt.any() else np.nan,
            "Mean_Reject_Share": round(d["rej_frac_sum"] / n_sim, 4),
        })
    return rows


def run_target_a(cfg_path: Path, out_dir: Path, mode: str = "quick") -> dict[str, pd.DataFrame]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_base = int(cfg["target_a_fixed_scores"]["seed"])
    max_workers = 1 if mode == "quick" else min(20, max(4, (os.cpu_count() or 8) - 4))

    if mode == "quick":
        df_dgp = run_synthetic_prechecks(cfg, out_dir, n_pop=20_000)
        null_tasks = [(200, 0.5, 0.75, 0.0, 0.9, 60, 200, seed_base + 1)]
        alt_tasks = [(200, 0.5, 0.75, 0.06, 0.6, 60, 200, seed_base + 1001)]
        mult_tasks = [(200, 6, 0.9, "global_null", 60, 100, seed_base + 5001)]
    else:
        df_dgp = run_synthetic_prechecks(cfg, out_dir, n_pop=200_000)
        n_boot_formal = 2000
        idx_seed = 0
        null_tasks = []
        for n in [100, 200, 400, 600]:
            for prev in [0.3, 0.5]:
                for auc_a in [0.65, 0.75]:
                    for rho in [0.3, 0.6, 0.9]:
                        idx_seed += 1
                        null_tasks.append((n, prev, auc_a, 0.0, rho, 5000, n_boot_formal, seed_base + idx_seed))
        alt_tasks = []
        for n in [100, 200, 400, 600]:
            for prev in [0.3, 0.5]:
                for auc_a in ([0.75] if prev == 0.3 else [0.65, 0.75]):
                    for rho in [0.3, 0.6, 0.9]:
                        for delta in [0.03, 0.06, 0.10]:
                            idx_seed += 1
                            alt_tasks.append((n, prev, auc_a, delta, rho, 2000, n_boot_formal, seed_base + 1000 + idx_seed))
        mult_tasks = []
        for n in [200, 400]:
            for m_fam in [1, 6, 30]:
                for rho_m in [0.6, 0.9]:
                    for smode in ["global_null", "sparse_alt"]:
                        idx_seed += 1
                        n_s = 2000 if m_fam < 30 else 1000
                        mult_tasks.append((n, m_fam, rho_m, smode, n_s, 1000, seed_base + 5000 + idx_seed))

    def _run_pool(fn, tasks):
        rows = []
        if max_workers == 1 or len(tasks) <= 2:
            for t in tasks:
                rows.extend(fn(t))
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(fn, t) for t in tasks]
                for fut in as_completed(futs):
                    rows.extend(fut.result())
        return rows

    df_null = pd.DataFrame(_run_pool(_worker_sim_cell, null_tasks)).sort_values(["N", "Prevalence", "AUC_A", "Rho", "Method"]).reset_index(drop=True)
    df_alt = pd.DataFrame(_run_pool(_worker_sim_cell, alt_tasks)).sort_values(["N", "Prevalence", "AUC_A", "Delta_True", "Rho", "Method"]).reset_index(drop=True)
    df_mult = pd.DataFrame(_run_pool(_worker_mult_rep, mult_tasks)).sort_values(["N", "Family_Size_m", "WithinClass_Rho", "Scenario", "Method", "Multiplicity_Procedure"]).reset_index(drop=True)

    df_null.to_csv(out_dir / "type1_error_calibration.csv", index=False, encoding="utf-8-sig")
    df_alt.to_csv(out_dir / "power_results.csv", index=False, encoding="utf-8-sig")
    df_mult.to_csv(out_dir / "multiplicity_calibration.csv", index=False, encoding="utf-8-sig")
    return {"dgp": df_dgp, "null": df_null, "alt": df_alt, "mult": df_mult}


def main() -> None:
    parser = argparse.ArgumentParser(description="Formal Target A fixed-score calibration simulation.")
    parser.add_argument("--mode", choices=["quick", "formal"], default="quick")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "simulation_config.yaml")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "target_a")
    args = parser.parse_args()
    res = run_target_a(args.config, args.out_dir, mode=args.mode)
    print(f"Target A ({args.mode}) complete: null={len(res['null'])} rows, alt={len(res['alt'])} rows, mult={len(res['mult'])} rows -> {args.out_dir}")


if __name__ == "__main__":
    main()
