import os
import sys
import numpy as np
import pandas as pd

import statsmodels.api as sm
from statsmodels.iolib.summary2 import summary_col

from linearmodels.panel import PanelOLS


PARQUET_PATH = "./data/panel_2000_2019_cellwise.parquet"

CSV_COLUMNS = [
    "year", "row", "column", "x", "y",
    "netmigration", "GDP",
    "pre_lag30slope", "pre_lag30mean", "pre_lag50slope", "pre_lag50mean",
    "tmp_lag30slope", "tmp_lag30mean", "tmp_lag50slope", "tmp_lag50mean",
]


def ensure_outputs_dir(path="outputs"):
    os.makedirs(path, exist_ok=True)
    return path


def make_entity_id(df: pd.DataFrame) -> pd.Series:
    """
    Create a stable panel entity identifier per grid cell.
    Uses (row, column). If those are missing, falls back to (x, y).
    """
    if {"row", "column"}.issubset(df.columns):
        return df["row"].astype(str) + "_" + df["column"].astype(str)
    elif {"x", "y"}.issubset(df.columns):
        return df["x"].astype(str) + "_" + df["y"].astype(str)
    else:
        raise ValueError("Cannot create entity_id: need either (row, column) or (x, y).")


def prep_data(df: pd.DataFrame) -> pd.DataFrame:
    # Keep only expected columns if present
    missing = [c for c in CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in parquet: {missing}")

    df = df[CSV_COLUMNS].copy()

    # Basic type coercions
    df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)

    # Create entity_id
    df["entity_id"] = make_entity_id(df)

    return df


def run_pooled_ols(df: pd.DataFrame, y_col: str, x_cols: list[str], model_name: str):
    """
    Pooled OLS with intercept. Robust SE (HC3) by default.
    """
    d = df[[y_col] + x_cols].dropna().copy()

    y = d[y_col].astype(float)
    X = d[x_cols].astype(float)
    X = sm.add_constant(X, has_constant="add")

    model = sm.OLS(y, X)
    res = model.fit(cov_type="HC3")  # robust to heteroskedasticity

    return res, d.shape[0], model_name


from linearmodels.panel import PanelOLS

def drop_no_within_variation(d: pd.DataFrame, x_cols: list[str]) -> tuple[list[str], list[str]]:
    """
    Drop regressors that have zero within-entity variation over time.
    Works across pandas versions (no GroupBy.std(skipna=...)).
    """
    keep = []
    dropped = []

    ent = d.index.get_level_values(0)

    for c in x_cols:
        # Compute within-entity std across time, NA-safe
        within_std = d[c].groupby(ent).apply(lambda s: s.dropna().std())

        # If all entities have 0 (or NaN) within-std, then no within variation
        max_std = np.nanmax(within_std.to_numpy()) if len(within_std) else np.nan
        if (not np.isfinite(max_std)) or max_std == 0:
            dropped.append(c)
        else:
            keep.append(c)

    return keep, dropped



def run_twfe(df: pd.DataFrame, y_col: str, x_cols: list[str], model_name: str):
    """
    Two-way fixed effects (entity + time) with robust handling of rank deficiency.
    - Drops regressors with no within-entity variation
    - Uses drop_absorbed=True
    - Uses check_rank=False to proceed when exog matrix is rank-deficient
    - Clusters SE by entity
    """
    d = df[["entity_id", "year", y_col] + x_cols].dropna().copy()
    d = d.set_index(["entity_id", "year"]).sort_index()

    # Drop regressors that cannot be identified with entity FE
    x_keep, dropped_no_within = drop_no_within_variation(d, x_cols)

    if len(x_keep) == 0:
        raise ValueError(
            f"{model_name}: All regressors have zero within-entity variation; TWFE cannot be estimated."
        )

    y = d[y_col].astype(float)
    X = d[x_keep].astype(float)

    mod = PanelOLS(
        y, X,
        entity_effects=True,
        time_effects=True,
        drop_absorbed=True,
        check_rank=False,   # key change
    )

    res = mod.fit(cov_type="clustered", cluster_entity=True)

    return res, d.shape[0], model_name, dropped_no_within, x_keep



def save_text(path: str, text: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def ols_results_table(ols_results, model_titles):
    """
    A compact comparative table for OLS models using statsmodels summary_col.
    """
    info_dict = {
        "N": lambda r: f"{int(r.nobs)}",
        "R2": lambda r: f"{r.rsquared:.4f}",
        "Adj. R2": lambda r: f"{r.rsquared_adj:.4f}",
    }
    return summary_col(
        ols_results,
        stars=True,
        float_format="%.6f",
        model_names=model_titles,
        info_dict=info_dict
    )


def main():
    outdir = ensure_outputs_dir("outputs")

    if not os.path.exists(PARQUET_PATH):
        raise FileNotFoundError(
            f"Could not find {PARQUET_PATH}. Put the script in the same folder as the parquet, "
            f"or change PARQUET_PATH."
        )

    print(f"Reading: {PARQUET_PATH}")
    df = pd.read_parquet(PARQUET_PATH)
    df = prep_data(df)

    y_col = "netmigration"

    x_cols_lag30 = [
        "GDP",
        "pre_lag30mean", "pre_lag30slope",
        "tmp_lag30mean", "tmp_lag30slope",
    ]

    x_cols_lag50 = [
        "GDP",
        "pre_lag50mean", "pre_lag50slope",
        "tmp_lag50mean", "tmp_lag50slope",
    ]

    specs = [
        ("lag30", x_cols_lag30),
        ("lag50", x_cols_lag50),
    ]

    all_ols = []
    all_ols_titles = []

    # Run all models and save full summaries
    for tag, xcols in specs:
        # 1) Pooled OLS
        ols_res, n_ols, name_ols = run_pooled_ols(
            df=df,
            y_col=y_col,
            x_cols=xcols,
            model_name=f"OLS_{tag}"
        )
        all_ols.append(ols_res)
        all_ols_titles.append(f"OLS {tag}")

        ols_summary_path = os.path.join(outdir, f"{name_ols}_summary.txt")
        save_text(ols_summary_path, ols_res.summary().as_text())
        print(f"Saved OLS summary ({tag}) to: {ols_summary_path} (N={n_ols})")

        # # 2) Two-way FE
        # fe_res, n_fe, name_fe, dropped_no_within, x_used = run_twfe(
        #     df=df,
        #     y_col=y_col,
        #     x_cols=xcols,
        #     model_name=f"TWFE_{tag}"
        # )

        # print(f"TWFE ({tag}) used regressors: {x_used}")
        # if dropped_no_within:
        #     print(f"TWFE ({tag}) dropped (no within variation): {dropped_no_within}")


        # fe_summary_path = os.path.join(outdir, f"{name_fe}_summary.txt")
        # save_text(fe_summary_path, str(fe_res.summary))
        # print(f"Saved TWFE summary ({tag}) to: {fe_summary_path} (N={n_fe})")

        # # Also export TWFE coefficients table
        # fe_coef = fe_res.params.to_frame(name="coef")
        # fe_coef["std_err"] = fe_res.std_errors
        # fe_coef["t_stat"] = fe_res.tstats
        # fe_coef["p_value"] = fe_res.pvalues

        # fe_coef_path = os.path.join(outdir, f"{name_fe}_coefficients.csv")
        # fe_coef.to_csv(fe_coef_path, index=True)
        # print(f"Saved TWFE coefficients ({tag}) to: {fe_coef_path}")

    # Save a compact comparative OLS table (lag30 vs lag50)
    ols_compact = ols_results_table(all_ols, all_ols_titles)
    ols_table_path = os.path.join(outdir, "OLS_comparison_table.txt")
    save_text(ols_table_path, ols_compact.as_text())
    print(f"Saved OLS comparison table to: {ols_table_path}")

    # Save a minimal “run log” with key metadata
    log_lines = []
    log_lines.append("Model run completed.\n")
    log_lines.append(f"Input parquet: {os.path.abspath(PARQUET_PATH)}\n")
    log_lines.append(f"Total rows in parquet: {len(df)}\n")
    log_lines.append(f"Unique entities (cells): {df['entity_id'].nunique()}\n")
    log_lines.append(f"Year range: {df['year'].min()} - {df['year'].max()}\n")

    log_path = os.path.join(outdir, "run_metadata.txt")
    save_text(log_path, "".join(log_lines))
    print(f"Saved run metadata to: {log_path}")

    print("\nDone. See the 'outputs' folder for all model results.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)
