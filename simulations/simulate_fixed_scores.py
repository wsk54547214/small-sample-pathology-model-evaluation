from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from inference_methods import hanley_mcneil_paired_legacy, paired_bootstrap_fixed, paired_delong_test


def _binormal_d(auc: float) -> float:
    return float(np.sqrt(2.0) * norm.ppf(np.clip(auc, 1e-6, 1.0 - 1e-6)))


def generate_binormal_pair(
    n: int, prevalence: float, auc_a: float, delta_auc: float, rho: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Known-truth joint binormal generator with exact population AUC_A and AUC_B = AUC_A - delta_auc."""
    n_pos = int(round(n * prevalence))
    n_pos = max(min(n_pos, n - 5), 5)
    y = np.zeros(n, dtype=int)
    y[:n_pos] = 1
    rng.shuffle(y)

    z = rng.normal(size=n)
    e = rng.normal(size=n)
    d_a = _binormal_d(auc_a)
    d_b = _binormal_d(auc_a - delta_auc)
    s_a = z + d_a * y
    s_b = rho * z + np.sqrt(max(1.0 - rho * rho, 0.0)) * e + d_b * y
    return y, s_a, s_b


def run_pilot_fixed_scores(pilot_cfg: dict[str, Any], seed: int, log) -> pd.DataFrame:
    """Small-scale pilot across representative cells to verify runtime, CI coverage, and Type I error."""
    rng = np.random.default_rng(seed)
    n_sim = int(pilot_cfg["n_sim_pilot"])
    n_boot = int(pilot_cfg["n_boot_inner_pilot"])
    auc_a = float(pilot_cfg["auc_baseline"][0])

    cells = [
        (n, prev, rho, delta)
        for n in pilot_cfg["n_patients"]
        for prev in pilot_cfg["prevalence"]
        for rho in pilot_cfg["score_corr_rho"]
        for delta in pilot_cfg["delta_auc"]
    ]
    # Keep pilot lean & representative: evaluate (n in {100,200,400}, prev=0.5, rho in {0.3,0.6,0.9}, delta in {0,0.06}) + prev=0.3 boundary at n=100
    selected = [c for c in cells if (c[1] == 0.5) or (c[0] == 100 and c[1] == 0.3 and c[2] == 0.9)]
    log.info("  - Target A 小规模试运行: %d 个代表情景 x %d 外层模拟 x %d 内层 Bootstrap", len(selected), n_sim, n_boot)

    rows = []
    for (n, prev, rho, delta) in selected:
        t0 = time.perf_counter()
        n_pos = int(round(n * prev))
        n_neg = n - n_pos

        rec = {m: {"rej": [], "cov": [], "width": [], "nan_n": 0}
               for m in ["Paired_DeLong", "Boot_Simple", "Boot_Stratified", "Legacy_LatentRho"]}

        for _ in range(n_sim):
            y, s_a, s_b = generate_binormal_pair(n, prev, auc_a, delta, rho, rng)

            dl = paired_delong_test(y, s_a, s_b)
            bs = paired_bootstrap_fixed(y, s_a, s_b, n_boot=n_boot, rng=rng, stratified=False)
            bt = paired_bootstrap_fixed(y, s_a, s_b, n_boot=n_boot, rng=rng, stratified=True)
            lg = hanley_mcneil_paired_legacy(dl["auc_a"], dl["auc_b"], n_pos, n_neg, rho)

            for key, res, use_rej_ci in [
                ("Paired_DeLong", dl, False),
                ("Boot_Simple", bs, True),
                ("Boot_Stratified", bt, True),
                ("Legacy_LatentRho", lg, False),
            ]:
                lo, hi, pv = res["ci_lo"], res["ci_hi"], res["p"]
                if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(pv)):
                    rec[key]["nan_n"] += 1
                    continue
                rej = int(res["rej_ci"] == 1.0) if use_rej_ci else int(pv < 0.05)
                rec[key]["rej"].append(rej)
                rec[key]["cov"].append(int(lo <= delta <= hi))
                rec[key]["width"].append(float(hi - lo))

        dt = time.perf_counter() - t0
        est_5k_sec = dt * (5000.0 / n_sim)
        for mname, d in rec.items():
            nv = len(d["rej"])
            rr = float(np.mean(d["rej"])) if nv else np.nan
            cr = float(np.mean(d["cov"])) if nv else np.nan
            mc_se = float(np.sqrt(rr * (1.0 - rr) / nv)) if nv else np.nan
            rows.append({
                "N": n,
                "Prevalence": prev,
                "AUC_A_True": auc_a,
                "Delta_True": delta,
                "Delta_Definition": "AUC_A_minus_AUC_B",
                "Rho_Latent": rho,
                "Method": mname,
                "Pilot_N_Sim": n_sim,
                "Valid_Sim": nv,
                "NaN_Count": d["nan_n"],
                "Reject_Rate_Alpha05": round(rr, 4),
                "MC_SE_Reject": round(mc_se, 4),
                "CI95_Coverage": round(cr, 4),
                "Mean_CI95_Width": round(float(np.mean(d["width"])), 4) if nv else np.nan,
                "Pilot_Wall_Sec": round(dt, 2),
                "Est_5000Sim_Sec": round(est_5k_sec, 1),
            })
        log.info("    n=%3d prev=%.1f rho=%.1f d=%.2f | DeLong rej=%.3f cov=%.3f | BootSimp rej=%.3f cov=%.3f | Legacy rej=%.3f | t=%.2fs",
                 n, prev, rho, delta,
                 np.mean(rec["Paired_DeLong"]["rej"]), np.mean(rec["Paired_DeLong"]["cov"]),
                 np.mean(rec["Boot_Simple"]["rej"]), np.mean(rec["Boot_Simple"]["cov"]),
                 np.mean(rec["Legacy_LatentRho"]["rej"]), dt)
    return pd.DataFrame(rows)
