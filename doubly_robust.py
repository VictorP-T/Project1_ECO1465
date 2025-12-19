#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 16 13:56:12 2025

@author: victorpoulin-therrien
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMRegressor


# ----------------------------
DATA_PATH = "/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/df_week3_OLS.pkl"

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

T_treatment = ["arm_free_only", "arm_villf", "arm_vill10", "arm_indivf", "arm_indiv10"]
T_control = "arm_10_only"

C = [
    "prov_BOULKIEMDE", "prov_COMOE", "prov_GANZOURGOU", "prov_GNAGNA",
    "prov_GOURMA", "prov_HOUET", "prov_KOMONDJARI", "prov_KOURITENGA",
    "prov_KOURWEOGO", "prov_MOUHOUN", "prov_NAMENTENGA", "prov_NAYALA",
    "prov_OUBRITENGA", "prov_PASSORE", "prov_SANGUIE", "prov_SANMATENGA",
    "prov_TUY", "prov_YATENGA", "prov_ZONDOMA", "prov_BALE"
]

CLUSTER_COL = "new_hhid"   # <- your health center ID


# ----------------------------
# HELPERS
# ----------------------------
def cluster_robust_se_mean(psi, clusters):
    """
    Cluster-robust SE for mean(psi).
    psi: (n,) influence values
    clusters: (n,) cluster labels
    """
    psi = np.asarray(psi)
    n = psi.shape[0]
    ate = psi.mean()
    centered = psi - ate

    s = pd.Series(centered).groupby(clusters).sum().values
    G = len(s)

    var = (s @ s) / (n ** 2)

    # small-sample correction
    if G > 1:
        var *= G / (G - 1)

    return float(np.sqrt(var))

def aipw_crossfit(df, y_col, t_col, w_cols, cluster_col, K=3, clip=0.01, seed=42):
    """
    AIPW / doubly-robust ATE with cross-fitting.
    - Propensity: logistic regression
    - Outcome regression: flexible ML regressors for E[Y|X,T=1], E[Y|X,T=0]
    - GroupKFold by cluster_col
    - Cluster-robust SE for mean influence function
    """
    Yv = df[y_col].astype(float).to_numpy()
    Tv = df[t_col].astype(int).to_numpy()
    Wv = df[w_cols].astype(float).to_numpy()
    groups = df[cluster_col].to_numpy()

    n = len(df)
    mu1 = np.zeros(n)
    mu0 = np.zeros(n)
    ehat = np.zeros(n)

    splitter = GroupKFold(n_splits=K)
    splits = splitter.split(Wv, Tv, groups=groups)

    for train_idx, test_idx in splits:
        Wtr, Wte = Wv[train_idx], Wv[test_idx]
        Ytr, Ttr = Yv[train_idx], Tv[train_idx]

        # Propensity e(X)
        prop = LogisticRegression(max_iter=5000, solver="lbfgs")
        prop.fit(Wtr, Ttr)
        ehat[test_idx] = prop.predict_proba(Wte)[:, 1]

        # Outcome models (treat Y in {0,1} as continuous)
        m1 = LGBMRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=seed
        )
        m0 = LGBMRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=seed
        )

        m1.fit(Wtr[Ttr == 1], Ytr[Ttr == 1])
        m0.fit(Wtr[Ttr == 0], Ytr[Ttr == 0])

        mu1[test_idx] = m1.predict(Wte)
        mu0[test_idx] = m0.predict(Wte)

    # clip propensity scores
    ehat_raw = ehat.copy()
    ehat = np.clip(ehat, clip, 1 - clip)

    # AIPW influence function
    psi = (mu1 - mu0) + Tv * (Yv - mu1) / ehat - (1 - Tv) * (Yv - mu0) / (1 - ehat)
    ate = float(psi.mean())

    # cluster-robust SE
    se = cluster_robust_se_mean(psi, groups)

    ci_low = ate - 1.96 * se
    ci_high = ate + 1.96 * se

    clipped_share = float(np.mean((ehat_raw < clip) | (ehat_raw > 1 - clip)))

    return {
        "n": int(n),
        "ate": ate,
        "se": float(se),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ps_min": float(ehat_raw.min()),
        "ps_p01": float(np.quantile(ehat_raw, 0.01)),
        "ps_p50": float(np.quantile(ehat_raw, 0.50)),
        "ps_p99": float(np.quantile(ehat_raw, 0.99)),
        "ps_max": float(ehat_raw.max()),
        "ps_clipped_share": clipped_share
    }



# ----------------------------
np.random.seed(42)

df = pd.read_pickle(DATA_PATH)
df = df[df[Y[0]].notna()].copy()
print("Using sample size:", len(df))
print("Clustering by:", CLUSTER_COL, "| #clusters:", df[CLUSTER_COL].nunique())

y_col = Y[0]
w_cols = C + X

rows = []
for arm in T_treatment:
    df_sub = df[(df[arm] == 1) | (df[T_control] == 1)].copy()
    df_sub["treatment"] = df_sub[arm].astype(int)

    out = aipw_crossfit(
        df_sub,
        y_col=y_col,
        t_col="treatment",
        w_cols=w_cols,
        cluster_col=CLUSTER_COL,
        K=3,
        clip=0.01,
        seed=42
    )

    out["arm"] = arm
    out["N_treated"] = int(df_sub["treatment"].sum())
    out["N_control"] = int((df_sub["treatment"] == 0).sum())
    rows.append(out)

res = pd.DataFrame(rows)[
    ["arm", "n", "N_treated", "N_control", "ate", "se", "ci_low", "ci_high",
     "ps_min", "ps_p01", "ps_p50", "ps_p99", "ps_max", "ps_clipped_share"]
].sort_values("arm")

res.to_csv("aipw_dr_by_arm.csv", index=False)
print("\nSaved: aipw_dr_by_arm.csv")
print(res)
