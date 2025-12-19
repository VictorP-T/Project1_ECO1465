#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 16 17:00:56 2025

@author: victorpoulin-therrien
"""

import numpy as np
import pandas as pd
from scipy import stats
from matplotlib import pyplot as plt

from sklearn.metrics import mean_absolute_percentage_error, accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import dowhy
from dowhy import CausalModel

from econml.metalearners import SLearner, XLearner, TLearner
from econml.dml import LinearDML, CausalForestDML, DML
from econml.dr import DRLearner, SparseLinearDRLearner

from sklearn.linear_model import LinearRegression, LogisticRegression, LassoCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV

from lightgbm import LGBMRegressor, LGBMClassifier

import networkx as nx
from tqdm import tqdm

import warnings
warnings.filterwarnings('ignore')



# ----------------------------
OUTDIR = "/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Outputs/causal_forest_bins"

import os
os.makedirs(OUTDIR, exist_ok=True)

age_var = "an_bw_s3q5_age_b"
u5_var  = "an_bw_u5mortality_s9q4_b"


# Define  variable groups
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

# Treatment arms (excluding control)
T_treatment = ["arm_free_only", "arm_indiv10"]

# Control arm
T_control = "arm_10_only"

C = [
    "prov_BOULKIEMDE", "prov_COMOE", "prov_GANZOURGOU", "prov_GNAGNA",
    "prov_GOURMA", "prov_HOUET", "prov_KOMONDJARI", "prov_KOURITENGA",
    "prov_KOURWEOGO", "prov_MOUHOUN", "prov_NAMENTENGA", "prov_NAYALA",
    "prov_OUBRITENGA", "prov_PASSORE", "prov_SANGUIE", "prov_SANMATENGA",
    "prov_TUY", "prov_YATENGA", "prov_ZONDOMA", "prov_BALE"
]


# ----------------------------
# BIN HELPERS
# ----------------------------
age_bins = [18, 22, 26, 30, 34, 39]   # 18–38 support
age_labels = ["18–21", "22–25", "26–29", "30–33", "34–38"]

def make_age_bins(s):
    return pd.cut(s, bins=age_bins, labels=age_labels, right=False)

def make_u5_bins(s):
    # bins: 0 | 1–4 | 5–10 | 11–20 | 21–40 | 41+
    bins = [-0.1, 0.1, 4, 10, 20, 40, np.inf]
    labels = ["0", "1–4", "5–10", "11–20", "21–40", "41+"]
    return pd.cut(s, bins=bins, labels=labels)

def binned_cate_table(cf, df_sub, bin_series, var_name, arm_name):
    """
    cf: econml CausalForestDML object
    df_sub: subset data (arm vs control)
    bin_series: pd.Series of bins (categorical)
    Returns long-format table with n, mean, sd (CATE in pp too).
    """
    Xmat = df_sub[X].astype(float).values
    tau = cf.effect(Xmat).reshape(-1)

    tmp = pd.DataFrame({
        "bin": bin_series.astype(str).values,
        "tau": tau
    })
    tmp = tmp[tmp["bin"] != "nan"].copy()

    out = tmp.groupby("bin").agg(
        n=("tau", "size"),
        mean_cate=("tau", "mean"),
        sd_cate=("tau", "std")
    ).reset_index()

    out["arm"] = arm_name
    out["variable"] = var_name
    out["mean_cate_pp"] = 100 * out["mean_cate"]
    out["sd_cate_pp"] = 100 * out["sd_cate"]
    return out


# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_pickle("/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/df_week3_OLS.pkl")
df = df[df[Y[0]].notna()].copy()
print(f"Using sample size: {len(df)}\n")


# Store results across arms
all_long = []

# ----------------------------
# LOOP ARMS: FIT CF + BINNED CATEs
# ----------------------------
for treatment_arm in T_treatment:
    print(f"\n{'='*60}")
    print(f"Comparing: {treatment_arm} vs {T_control}")
    print('='*60)

    df_subset = df[(df[treatment_arm] == 1) | (df[T_control] == 1)].copy()
    df_subset["treatment"] = df_subset[treatment_arm].astype(int)

    print(f"Sample size: {len(df_subset)}")
    print(f"Treatment group: {df_subset['treatment'].sum()}")
    print(f"Control group: {(df_subset['treatment'] == 0).sum()}")

    model = CausalModel(
        data=df_subset,
        treatment="treatment",
        outcome=Y[0],
        effect_modifiers=X,
        common_causes=C
    )

    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)

    estimate = model.estimate_effect(
        identified_estimand=identified_estimand,
        method_name="backdoor.econml.dml.CausalForestDML",
        target_units="ate",
        method_params={
            "init_params": {
                "model_y": LGBMRegressor(n_estimators=500, max_depth=10, random_state=42),
                "model_t": LGBMClassifier(n_estimators=500, max_depth=10, random_state=42),
                "discrete_treatment": True,
                "discrete_outcome": True,
                "random_state": 42,
                "cv": 5
            },
            "fit_params": {}
        }
    )

    print("ATE:", estimate.value)
    try:
        print(estimate._estimator_object.ate_inference(X=df_subset[X], T0=0, T1=1))
    except Exception as e:
        print("ate_inference not available in this setup/version:", repr(e))

    # --- Extract the fitted econml object ---
    cf = estimate._estimator_object

    # --- Build bins ---
    age_b = make_age_bins(df_subset[age_var])
    u5_b  = make_u5_bins(df_subset[u5_var])

    # --- Binned CATE tables 
    long_age = binned_cate_table(cf, df_subset, age_b, "age", treatment_arm)
    long_u5  = binned_cate_table(cf, df_subset, u5_b,  "u5_mortality", treatment_arm)

    all_long.append(long_age)
    all_long.append(long_u5)


# ----------------------------
# EXPORT TABLES
# ----------------------------
long_df = pd.concat(all_long, ignore_index=True)
long_path = os.path.join(OUTDIR, "cf_binned_cate_long.csv")
long_df.to_csv(long_path, index=False)
print("\nSaved:", long_path)

# Wide tables for paper
age_wide = long_df[long_df["variable"] == "age"].pivot_table(
    index="bin",
    columns="arm",
    values=["n", "mean_cate_pp"],
    aggfunc="first"
).reset_index()

u5_wide = long_df[long_df["variable"] == "u5_mortality"].pivot_table(
    index="bin",
    columns="arm",
    values=["n", "mean_cate_pp"],
    aggfunc="first"
).reset_index()

age_wide_path = os.path.join(OUTDIR, "cf_binned_cate_age_wide.csv")
u5_wide_path  = os.path.join(OUTDIR, "cf_binned_cate_u5_wide.csv")

age_wide.to_csv(age_wide_path, index=False)
u5_wide.to_csv(u5_wide_path, index=False)

print("Saved:", age_wide_path)
print("Saved:", u5_wide_path)

print("\n=== Age binned CATEs (pp) ===")
print(age_wide)

print("\n=== Under-5 mortality binned CATEs (pp) ===")
print(u5_wide)
