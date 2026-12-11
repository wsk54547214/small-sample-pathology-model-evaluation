"""Formal inner bootstrap budget sensitivity audit (B = 60, 500, 2,000) across 4 anchor scenarios."""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import wp06_bb_formal as bbm  # noqa: E402


def run_bootstrap_audit(out_dir: Path, mode: str = "quick") -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode == "quick":
        scenarios = [("Sym_Null_N100", 100, 0.50, "mod_0.6", 0.0, False)]
        b_list = [60, 120]
        n_sim = 15
        n_rep_oracle = 50
        max_workers = 1
    else:
        scenarios = [
            ("Sym_Null_N100", 100, 0.50, "mod_0.6", 0.0, False),
            ("Asym_Null_N200", 200, 0.50, "mod_0.6", 0.0, True),
            ("Asym_Alt06_N200", 200, 0.50, "mod_0.6", 0.06, True),
            ("Asym_Alt06_N600", 600, 0.50, "mod_0.6", 0.06, True),
        ]
        b_list = [60, 500, 2000]
        n_sim = 150
        n_rep_oracle = 1000
        max_workers = min(8, max(2, (os.cpu_count() or 8) - 2))

    boot_tasks = []
    for s_i, (s_name, n, prev, cmode, dtarg, asym) in enumerate(scenarios):
        td, td_sd, _ = bbm._oracle_algorithm_truth(n, prev, cmode, dtarg, asym, seed=20261117 + s_i * 11, n_rep_tr=n_rep_oracle)
        oracle_mc_se = td_sd / np.sqrt(float(n_rep_oracle)) if (dtarg != 0.0 or asym) else 0.0
        for b_cnt in b_list:
            boot_tasks.append((s_name, n, prev, cmode, dtarg, asym, td, oracle_mc_se, b_cnt, 20261117 + s_i * 100 + b_cnt))

    boot_rows = []
    if max_workers == 1 or len(boot_tasks) <= 2:
        for t in boot_tasks:
            res = bbm._worker_crossed_calib((t[1], t[2], t[3], t[4], t[5], t[6], n_sim, t[8], t[9]))
            for r in res:
                if r["Method"] in {"T0E1_Boot_TestOnly", "T1E1_Crossed_TrainBoot_TestBoot"}:
                    boot_rows.append({
                        "Scenario": t[0],
                        "Inner_Boot_B": t[8],
                        "Method": r["Method"],
                        "Delta_Definition": "AUC_B_minus_AUC_A",
                        "N_Sim": r["N_Sim"],
                        "True_Delta_Alg": round(t[6], 5),
                        "Oracle_Truth_MC_SE": round(t[7], 5),
                        "Reject_Rate_Alpha05": r["Reject_Rate_Alpha05"],
                        "Alg_CI95_Coverage": r["Alg_CI95_Coverage"],
                        "Cov_MC_CI95": r["Cov_MC_CI95"],
                        "Mean_CI95_Width": r["Mean_CI95_Width"],
                        "Mean_Est_SE": r["Mean_Est_SE"],
                        "Wall_Sec": r["Wall_Sec"],
                    })
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            fut_map = {
                ex.submit(bbm._worker_crossed_calib, (t[1], t[2], t[3], t[4], t[5], t[6], n_sim, t[8], t[9])): t
                for t in boot_tasks
            }
            for fut in as_completed(fut_map):
                s_name, _, _, _, _, _, td, oracle_mc_se, b_cnt, _ = fut_map[fut]
                for r in fut.result():
                    if r["Method"] in {"T0E1_Boot_TestOnly", "T1E1_Crossed_TrainBoot_TestBoot"}:
                        boot_rows.append({
                            "Scenario": s_name,
                            "Inner_Boot_B": b_cnt,
                            "Method": r["Method"],
                            "Delta_Definition": "AUC_B_minus_AUC_A",
                            "N_Sim": r["N_Sim"],
                            "True_Delta_Alg": round(td, 5),
                            "Oracle_Truth_MC_SE": round(oracle_mc_se, 5),
                            "Reject_Rate_Alpha05": r["Reject_Rate_Alpha05"],
                            "Alg_CI95_Coverage": r["Alg_CI95_Coverage"],
                            "Cov_MC_CI95": r["Cov_MC_CI95"],
                            "Mean_CI95_Width": r["Mean_CI95_Width"],
                            "Mean_Est_SE": r["Mean_Est_SE"],
                            "Wall_Sec": r["Wall_Sec"],
                        })

    df_boot = pd.DataFrame(boot_rows).sort_values(["Scenario", "Method", "Inner_Boot_B"]).reset_index(drop=True)
    fname = "wp16_05_wp06_bootstrap_60_500_2000.csv" if mode == "formal" else "wp16_05_bootstrap_audit_quick.csv"
    df_boot.to_csv(out_dir / fname, index=False, encoding="utf-8-sig")
    return df_boot


def main() -> None:
    parser = argparse.ArgumentParser(description="Inner bootstrap budget sensitivity audit.")
    parser.add_argument("--mode", choices=["quick", "formal"], default="quick")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "bootstrap_audit")
    args = parser.parse_args()
    df = run_bootstrap_audit(args.out_dir, mode=args.mode)
    print(f"Bootstrap audit ({args.mode}) complete: {len(df)} rows -> {args.out_dir}")


if __name__ == "__main__":
    main()
