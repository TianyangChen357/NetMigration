# two_way_fe.py
# Usage: python two_way_fe.py
# Requires: pip install linearmodels pandas numpy

import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS

# === User-configurable bits ===
csv_path   = "./data//panel_2000_2019_cellwise_with_country.parquet"
id_vars    = ["row", "column"]
time_var   = "year"
dep_var    = "netmigration"
indep_vars = ["GDP",
        "pre_lag50slope",
        "tmp_lag50slope",]

# === Load & basic prep ===
df = pd.read_parquet(csv_path)

# Drop rows with NA in variables we actually use
cols_needed = id_vars + [time_var, dep_var] + indep_vars
df = df.dropna(subset=cols_needed).copy()

# Create integer entity id from (lat, lon) pair (stable ordering)
df["cell_id"] = df.groupby(id_vars, sort=False).ngroup()

# (Optional but helpful) ensure numeric dtypes
for c in [dep_var] + indep_vars:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=[dep_var] + indep_vars)

# Set a MultiIndex [entity, time] as required by PanelOLS' formula interface

df = df.set_index(["cell_id", "year"]).sort_index()


# ensure clean cluster ids: 0..C-1
df["cty_cluster"] = pd.factorize(df["GID_0"], sort=True)[0].astype(np.int32)

# if you're using other_effects too, also pass the factorized version there
other = df[["cty_cluster"]]

formula = f"{dep_var} ~ 1 + {' + '.join(indep_vars)} + TimeEffects"

mod = PanelOLS.from_formula(
    formula,
    data=df,
    drop_absorbed=True,
    other_effects=other, 
    check_rank=False
)

# res = mod.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)


# Two-way clustered covariance: cluster by entity and time.
# res = mod.fit(cov_type="clustered", cluster_entity=True, cluster_time=True,)

res = mod.fit(
    cov_type="clustered",
    clusters=df[["cty_cluster"]]
)
# res = mod.fit(cov_type="clustered", cluster_entity=True, cluster_time=True,)

print(res.summary)

# Save a text summary to disk as well
with open("two_way_fe_summary.txt", "w") as f:
    f.write(str(res.summary))

# === (Optional) Extract tidy results for downstream use ===
coef = res.params.rename("coef")
se   = res.std_errors.rename("std_err")
tval = res.tstats.rename("t")
pval = res.pvalues.rename("p")
out = pd.concat([coef, se, tval, pval], axis=1)
out.to_csv("two_way_fe_coefficients.csv")
print("\nSaved: two_way_fe_summary.txt and two_way_fe_coefficients.csv")
