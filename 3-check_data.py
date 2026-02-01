"""
Compute descriptive statistics for selected columns in:
  data\panel_2000_2019_cellwise.csv

Output:
  data\panel_2000_2019_cellwise_stats.csv
"""

import os
import numpy as np
import pandas as pd

CSV_PATH = r"data\panel_2000_2019_cellwise.csv"
OUT_CSV  = r"data\panel_2000_2019_cellwise_stats.csv"

CSV_COLUMNS = [
    "netmigration", "GDP",
    "pre_lag30slope", "pre_lag30mean", "pre_lag50slope", "pre_lag50mean",
    "tmp_lag30slope", "tmp_lag30mean", "tmp_lag50slope", "tmp_lag50mean",
]


def compute_stats(s: pd.Series) -> dict:
    s = pd.to_numeric(s, errors="coerce")
    s = s.replace([np.inf, -np.inf], np.nan)

    return {
        "count": s.count(),
        "missing": s.isna().sum(),
        "mean": s.mean(),
        "std": s.std(),
        "min": s.min(),
        "p01": s.quantile(0.01),
        "p05": s.quantile(0.05),
        "p25": s.quantile(0.25),
        "p50": s.quantile(0.50),
        "p75": s.quantile(0.75),
        "p95": s.quantile(0.95),
        "p99": s.quantile(0.99),
        "max": s.max(),
    }


def main():
    df = pd.read_csv(CSV_PATH, usecols=CSV_COLUMNS, low_memory=False)

    rows = []
    for col in CSV_COLUMNS:
        stats = compute_stats(df[col])
        stats["column"] = col
        rows.append(stats)

    stats_df = pd.DataFrame(rows).set_index("column")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    stats_df.to_csv(OUT_CSV, float_format="%.6g")

    print(f"Statistics written to: {OUT_CSV}")


if __name__ == "__main__":
    main()
