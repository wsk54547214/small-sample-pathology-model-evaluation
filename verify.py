"""Compare a formal simulation replay with the accompanying study data."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
for name, rows in [("wp10_tiered_decision_simulation.csv", 128),
                   ("wp10_cost_penalty_utility_matrix.csv", 80)]:
    expected = pd.read_csv(root / "data/aggregate_results/Table_S3_RuleD_Decision_Matrix.csv" if rows == 128 else root / "run" / name)
    observed = pd.read_csv(root / "replay" / name)
    if len(expected) != rows:
        raise ValueError(f"Unexpected reference row count for {name}")
    pd.testing.assert_frame_equal(expected, observed, check_exact=True)
    print(f"{name}: all {rows} rows match")
