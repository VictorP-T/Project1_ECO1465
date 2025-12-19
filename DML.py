#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 18:41:41 2025

@author: victorpoulin-therrien
"""

import numpy as np
import pandas as pd
from scipy import stats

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

from matplotlib import pyplot as plt

from lightgbm import LGBMRegressor, LGBMClassifier

import networkx as nx

from tqdm import tqdm


def elast(data, y, t):
    return (np.sum((data[t] - data[t].mean()) * (data[y] - data[y].mean())) /
            np.sum((data[t] - data[t].mean())**2))


def cumulative_gain(dataset, prediction, y, t, min_periods=30, steps=100):
    size = dataset.shape[0]
    ordered_df = dataset.sort_values(prediction, ascending=False).reset_index(drop=True)
    n_rows = list(range(min_periods, size, size // steps)) + [size]
    return np.array([elast(ordered_df.head(rows), y, t) * (rows / size) for rows in n_rows])

# Define your variable groups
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
T_treatment = [
    "arm_free_only", "arm_indiv10"
]

# Control arm
T_control = "arm_10_only"

C = [
    "prov_BOULKIEMDE", "prov_COMOE", "prov_GANZOURGOU", "prov_GNAGNA",
    "prov_GOURMA", "prov_HOUET", "prov_KOMONDJARI", "prov_KOURITENGA",
    "prov_KOURWEOGO", "prov_MOUHOUN", "prov_NAMENTENGA", "prov_NAYALA",
    "prov_OUBRITENGA", "prov_PASSORE", "prov_SANGUIE", "prov_SANMATENGA",
    "prov_TUY", "prov_YATENGA", "prov_ZONDOMA", "prov_BALE"
]


# Load data
df = pd.read_pickle("/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/df_week3_OLS.pkl")

# Filter to only rows with observed outcome
df = df[df[Y[0]].notna()].copy()
print(f"Using sample size: {len(df)}\n")


# Loop over each treatment arm
for treatment_arm in T_treatment:
    print(f"\n{'='*60}")
    print(f"Comparing: {treatment_arm} vs {T_control}")
    print('='*60)
    
    # Create subset with only treatment arm and control
    df_subset = df[(df[treatment_arm] == 1) | (df[T_control] == 1)].copy()
    
    # Create binary treatment variable (1 = treatment, 0 = control)
    df_subset['treatment'] = df_subset[treatment_arm].astype(int)
    
    print(f"Sample size: {len(df_subset)}")
    print(f"Treatment group: {df_subset['treatment'].sum()}")
    print(f"Control group: {(df_subset['treatment'] == 0).sum()}")
    
        # --- 1) Train/test split on this arm vs control ---
    train_df, test_df = train_test_split(
        df_subset,
        test_size=0.3,
        random_state=42,
        stratify=df_subset['treatment']
    )
    
    # --- 2) Build CausalModel on TRAIN ONLY ---
    model = CausalModel(
        data=df_subset,
        treatment='treatment',
        outcome=Y[0],
        effect_modifiers=X,
        common_causes=C
    )
    
    identified_estimand = model.identify_effect(
        proceed_when_unidentifiable=True
    )
    
    estimate = model.estimate_effect(
        identified_estimand=identified_estimand,
        method_name='backdoor.econml.dml.LinearDML',
        target_units='ate',
        method_params={
            'init_params': {
                'model_y': LGBMRegressor(n_estimators=500, max_depth=10),
                'model_t': LogisticRegression(),
                'discrete_treatment': True,
                'discrete_outcome': True,
                'random_state': 42,
                'cv': 5
            },
            'fit_params': {}
        }
    )
    
    print("ATE (train):", estimate.value)
    print(estimate._estimator_object.ate_inference(X=df_subset[X], T0=0, T1=1))
    
    # --- 3) Get CATEs on TEST set using econml object ---
    econml_est = estimate._estimator_object  # this is the LinearDML
    
    # CATE for each test observation, given X modifiers
    cate_test = econml_est.effect(X=test_df[X])
    
    
    # Get ATE and confidence intervals
    ate_inference = econml_est.ate_inference(X=test_df[X], T0=0, T1=1)
    ate_mean = ate_inference.mean_point[0]  # Extract scalar with [0]
    ate_ci_lower, ate_ci_upper = ate_inference.conf_int_mean()
    ate_ci_lower = ate_ci_lower[0]  # Extract scalar
    ate_ci_upper = ate_ci_upper[0]  # Extract scalar
    
    plt.figure()
    plt.hist(cate_test, bins=30, edgecolor="black", alpha=0.7)
    
    # Add mean line
    plt.axvline(
        ate_mean,
        linestyle="--",
        linewidth=1.5,
        color="blue",
        label=f"ATE = {ate_mean:.3f}"
    )
    
    # Add 95% CI lines in red
    plt.axvline(
        ate_ci_lower,
        linestyle=":",
        linewidth=1.5,
        color="red",
        label=f"95% CI: [{ate_ci_lower:.3f}, {ate_ci_upper:.3f}]"
    )
    plt.axvline(
        ate_ci_upper,
        linestyle=":",
        linewidth=1.5,
        color="red"
    )
    
    plt.xlabel("Estimated CATE")
    plt.ylabel("Observations")
    plt.title(f"Linear DML CATE distribution – {treatment_arm}")
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # Attach to test_df
    test_df = test_df.copy()
    test_df['cate'] = cate_test
    
    # --- 4) Compute cumulative gain on TEST set ---
    min_periods = 30
    steps = 100
    
    gain_curve_test = cumulative_gain(
        dataset=test_df,
        prediction="cate",
        y=Y[0],
        t="treatment",
        min_periods=min_periods,
        steps=steps
    )
    
    gain_curve_plot = np.concatenate([[0], gain_curve_test])
    x = np.arange(len(gain_curve_plot))
    
    
    
    cf_estimate = model.estimate_effect(
        identified_estimand=identified_estimand,
        method_name='backdoor.econml.dml.CausalForestDML',
        target_units='ate',
        method_params={
            'init_params': {
                'model_y': LGBMRegressor(n_estimators=500, max_depth=10),
                'model_t': LGBMClassifier(n_estimators=500, max_depth=10),
                'discrete_treatment': True,
                'discrete_outcome': True,
                'random_state': 42,
                'cv': 5
                },
            'fit_params': {}
            })
    print("ATE:", estimate.value)
    print(cf_estimate._estimator_object.ate_inference(X=test_df[X], T0=0, T1=1))
    
    # --- 3) Get CATEs on TEST set using econml object ---
    cf_econml_est = cf_estimate._estimator_object
    
    # CATE for each test observation, given X modifiers
    cf_cate_test = cf_econml_est.effect(X=test_df[X])
    
    # Get ATE and confidence intervals
    cf_ate_inference = cf_econml_est.ate_inference(X=test_df[X], T0=0, T1=1)
    cf_ate_mean = cf_ate_inference.mean_point  # Extract scalar with [0]
    # Let's check what conf_int_mean() actually returns
    cf_ci = cf_ate_inference.conf_int_mean()
    print(f"Type of cf_ci: {type(cf_ci)}")
    print(f"cf_ci content: {cf_ci}")
    
    # If it's a tuple of arrays or similar
    if isinstance(cf_ci, tuple):
        cf_ate_ci_lower, cf_ate_ci_upper = cf_ci
        print(f"Lower CI type: {type(cf_ate_ci_lower)}, value: {cf_ate_ci_lower}")
        print(f"Upper CI type: {type(cf_ate_ci_upper)}, value: {cf_ate_ci_upper}")
    
    plt.figure()
    plt.hist(cf_cate_test, bins=30, edgecolor="black", alpha=0.7)
    
    # Add mean line
    plt.axvline(
        cf_ate_mean,
        linestyle="--",
        linewidth=1.5,
        color="blue",
        label=f"ATE = {cf_ate_mean:.3f}"
    )
    
    # Add 95% CI lines in red
    plt.axvline(
        cf_ate_ci_lower,
        linestyle=":",
        linewidth=1.5,
        color="red",
        label=f"95% CI: [{cf_ate_ci_lower:.3f}, {cf_ate_ci_upper:.3f}]"
    )
    plt.axvline(
        cf_ate_ci_upper,
        linestyle=":",
        linewidth=1.5,
        color="red"
    )
    
    plt.xlabel("Estimated CATE (test set)")
    plt.ylabel("Number of observations")
    plt.title(f"Causal Forest DML CATE distribution – {treatment_arm}")
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # Attach to test_df
    cf_test_df = test_df.copy()
    cf_test_df['cate'] = cf_cate_test
    
    # --- 4) Compute cumulative gain on TEST set ---
    min_periods = 30
    steps = 100
    
    cf_gain_curve_test = cumulative_gain(
        dataset=cf_test_df,
        prediction="cate",
        y=Y[0],
        t="treatment",
        min_periods=min_periods,
        steps=steps
    )
    
    cf_gain_curve_plot = np.concatenate([[0], cf_gain_curve_test])
    cf_x = np.arange(len(cf_gain_curve_plot))
    
    
    baseline_ate = elast(test_df, Y[0], "treatment")
    
    plt.figure()
    
    # Cumulative gain curves
    plt.plot(x, gain_curve_plot,
             color="C0", label="Linear DML")
    plt.plot(cf_x, cf_gain_curve_plot,
             color="C1", label="Causal forest")
    
    # Baseline (you can keep just one if same ATE)
    plt.plot(
        [0, len(gain_curve_plot) - 1],
        [0, baseline_ate],
        linestyle="--", color="black", label="Baseline ATE"
    )
    
    plt.legend()
    plt.title("Cumulative Gain")
    plt.grid(True)
    plt.show()
    
    