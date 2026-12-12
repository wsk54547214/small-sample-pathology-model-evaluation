"""Rebuild rank tables from public partition summaries in isolation."""
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "aggregate_results"


def test_all_pairs_and_tables(tmp_path):
    work = tmp_path / "paired"
    shutil.copytree(ROOT / "paired", work, ignore=shutil.ignore_patterns(
        "inputs", "cells", "chunks", "Table_S*.csv", "__pycache__"))
    for script, table in [("summarize.py", 4), ("rankings.py", 2)]:
        subprocess.run([sys.executable, script], cwd=work, check=True)
        actual = pd.read_csv(work / f"Table_S{table}.csv")
        expected = pd.read_csv(next(DATA.glob(f"Table_S{table}_*.csv")))
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert len(expected) == 25
    full = expected.query("Sample_Size_n == Max_Available_N")
    assert full.Mean_Pairwise_Kendall_Tau.min() == 0.2857
    assert full.Mean_Pairwise_Kendall_Tau.max() == 0.5558


def test_scoring_consistency():
    rows = pd.read_csv(next(DATA.glob("Table_S3_*.csv")))
    assert len(rows) == 128
    assert (rows.groupby(["Scenario", "N", "Rho"]).Rule.nunique() == 4).all()
    assert (rows.N_Sim == 2000).all()
    actions = ["Adopt_Complex_Pct", "Retain_Candidate_Pct",
               "Prefer_Simple_Pct", "Withhold_Rank_Pct"]
    np.testing.assert_allclose(rows[actions].sum(axis=1), 100)
    gain = rows[rows.Scenario.str.startswith(("S3", "S4"))]
    assert (gain.Best_Challenger_Carried_Pct <= gain.Better_Than_Baseline_Carried_Pct).all()
    assert (gain.Better_Than_Baseline_Carried_Pct <= gain.Any_Challenger_Carried_Pct).all()
