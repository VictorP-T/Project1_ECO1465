#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 16 16:20:30 2025

@author: victorpoulin-therrien
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lightgbm import LGBMRegressor, LGBMClassifier
from econml.dml import CausalForestDML


# ----------------------------
# SETUP
# ----------------------------
Y = ["an_ew_any_deliveries_ab_s7q4"]

X = [
    "an_bw_polygamous_b",
    "an_bw_modern_cmeth_curr_s11q5_b",
    "bw_s2q19a_radioyn_b",
    "bh_s4q8_childdesired_b",
    "an_bw_s8q1_childdesired_b",
    "an_bw_u5mortality_s9q4_b",
    "an_agegap_b",
    "an_ew_pregnancies_before_BL_b",
    "an_bw_s3q5_age_b"
]

T_treatment = ["arm_free_only", "arm_indiv10"]
T_control = "arm_10_only"

C = [
    "prov_BOULKIEMDE", "prov_COMOE", "prov_GANZOURGOU", "prov_GNAGNA",
    "prov_GOURMA", "prov_HOUET", "prov_KOMONDJARI", "prov_KOURITENGA",
    "prov_KOURWEOGO", "prov_MOUHOUN", "prov_NAMENTENGA", "prov_NAYALA",
    "prov_OUBRITENGA", "prov_PASSORE", "prov_SANGUIE", "prov_SANMATENGA",
    "prov_TUY", "prov_YATENGA", "prov_ZONDOMA", "prov_BALE"
]

DATA_PATH = "/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/df_week3_OLS.pkl"
OUTDIR = "/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Outputs/causal_forest"
os.makedirs(OUTDIR, exist_ok=True)

np.random.seed(42)


# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_pickle(DATA_PATH)
df = df[df[Y[0]].notna()].copy()
print(f"Using sample size: {len(df)}")


# ----------------------------
# FIT CAUSAL FOREST (per contrast)
# ----------------------------
def fit_causal_forest(df_subset):
    """
    Fits CausalForestDML:
    - outcome model: regressor on {0,1} outcome (interpretable as probability)
    - treatment model: classifier for P(T=1|X,W)
    """
    Yv = df_subset[Y[0]].astype(float).values
    Tv = df_subset["treatment"].astype(int).values
    Xv = df_subset[X].astype(float).values
    Wv = df_subset[C].astype(float).values

    model_y = LGBMRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42
    )
    model_t = LGBMClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42
    )

    # Try to enable built-in inference
    try:
        cf = CausalForestDML(
            model_y=model_y,
            model_t=model_t,
            discrete_treatment=True,
            n_estimators=2000,
            min_samples_leaf=50,
            max_depth=20,
            cv=5,
            random_state=42,
            inference="blb"
        )
    except TypeError:
        cf = CausalForestDML(
            model_y=model_y,
            model_t=model_t,
            discrete_treatment=True,
            n_estimators=2000,
            min_samples_leaf=50,
            max_depth=20,
            cv=5,
            random_state=42
        )

    cf.fit(Y=Yv, T=Tv, X=Xv, W=Wv)
    return cf


models = {}
arm_samples = {}

for arm in T_treatment:
    df_sub = df[(df[arm] == 1) | (df[T_control] == 1)].copy()
    df_sub["treatment"] = df_sub[arm].astype(int)

    print("\n" + "=" * 70)
    print(f"Fitting causal forest: {arm} vs {T_control}")
    print(f"N = {len(df_sub)}, treated = {df_sub['treatment'].sum()}, control = {(df_sub['treatment']==0).sum()}")

    cf = fit_causal_forest(df_sub)
    models[arm] = cf
    arm_samples[arm] = df_sub


# ----------------------------
# PARTIAL DEPENDENCE CATE CURVES (smooth)
# Hold other X at mean, vary one X over a grid
# ----------------------------
def cate_curve(cf, x_mean_row, var_name, grid, want_ci=True):
    """
    cf: fitted econml CausalForestDML
    x_mean_row: (p,) array of mean X
    var_name: which X column to vary
    grid: array of values for that column
    want_ci: try to compute effect intervals if supported
    """
    p = len(X)
    idx = X.index(var_name)

    X_grid = np.tile(x_mean_row.reshape(1, p), (len(grid), 1))
    X_grid[:, idx] = grid

    tau = cf.effect(X_grid).reshape(-1)

    out = pd.DataFrame({"x": grid, "tau": tau})

    if want_ci:
        # Try interval methods if inference was enabled
        try:
            lo, hi = cf.effect_interval(X_grid)
            out["lo"] = lo.reshape(-1)
            out["hi"] = hi.reshape(-1)
        except Exception:
            pass

    return out


def overlay_curve_plot(df1, df2, label1, label2, title, xlabel, outpath):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    ax.plot(df1["x"], df1["tau"], label=label1)
    ax.plot(df2["x"], df2["tau"], label=label2)

    # Add CI bands if present
    if {"lo", "hi"}.issubset(df1.columns):
        ax.fill_between(df1["x"], df1["lo"], df1["hi"], alpha=0.15)
    if {"lo", "hi"}.issubset(df2.columns):
        ax.fill_between(df2["x"], df2["lo"], df2["hi"], alpha=0.15)

    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Estimated CATE (ITT on births)")
    ax.legend()

    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


# ----------------------------
# Define grids
# ----------------------------
# Use overall observed ranges (in your sample restriction)
age_var = "an_bw_s3q5_age_b"
u5_var = "an_bw_u5mortality_s9q4_b"

age_grid = np.linspace(df[age_var].quantile(0.05), df[age_var].quantile(0.95), 60)

u5_grid = np.linspace(df[u5_var].quantile(0.05), df[u5_var].quantile(0.95), 40)



# ----------------------------
# Build curves for each arm (holding others at arm-specific means)
# ----------------------------
label_free = "Free only"
label_ind = "Indiv+10%"

curves = {}

for arm, label in [("arm_free_only", label_free), ("arm_indiv10", label_ind)]:
    df_sub = arm_samples[arm]
    cf = models[arm]
    x_mean = df_sub[X].astype(float).mean().values

    curves[(arm, "age")] = cate_curve(cf, x_mean, age_var, age_grid, want_ci=True)
    curves[(arm, "u5")]  = cate_curve(cf, x_mean, u5_var,  u5_grid,  want_ci=True)


# ----------------------------
# Overlay plots 
# ----------------------------
overlay_curve_plot(
    curves[("arm_free_only", "age")],
    curves[("arm_indiv10", "age")],
    label1=label_free,
    label2=label_ind,
    title="Causal forest CATE by wife's age",
    xlabel="Wife's age",
    outpath=os.path.join(OUTDIR, "cf_cate_age_overlay.pdf")
)

overlay_curve_plot(
    curves[("arm_free_only", "u5")],
    curves[("arm_indiv10", "u5")],
    label1=label_free,
    label2=label_ind,
    title="Causal forest CATE by under-5 mortality perception",
    xlabel="Under-5 mortality (baseline)",
    outpath=os.path.join(OUTDIR, "cf_cate_u5_overlay.pdf")
)


# ----------------------------
# Variable importance
# ----------------------------
for arm in T_treatment:
    cf = models[arm]
    imp = getattr(cf, "feature_importances_", None)
    if imp is None:
        print(f"No feature_importances_ found for {arm}.")
        continue

    imp_df = pd.DataFrame({"feature": X, "importance": imp}).sort_values("importance", ascending=False)
    out_csv = os.path.join(OUTDIR, f"cf_feature_importance_{arm}.csv")
    imp_df.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")
