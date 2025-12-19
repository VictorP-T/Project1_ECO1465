#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov  2 13:43:19 2025

@author: victorpoulin-therrien
"""

import dowhy
from dowhy import CausalModel
import pandas as pd
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')
import warnings
warnings.filterwarnings('ignore')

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
    "arm_free_only", "arm_villf", "arm_vill10",
    "arm_indivf", "arm_indiv10"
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

def create_simple_graph():
    """Create a simple causal graph with generic treatment node"""
    G = nx.DiGraph()
    
    # Add nodes
    all_nodes = ['treatment'] + C + X + Y
    G.add_nodes_from(all_nodes)
    
    # Add edges
    edges = []
    
    # C -> treatment (provinces affect treatment assignment)
    for c in C:
        edges.append((c, 'treatment'))
    
    # C -> X (provinces affect covariates)
    for c in C:
        for x in X:
            edges.append((c, x))
    
    # X -> Y (covariates affect outcome)
    for x in X:
        for y in Y:
            edges.append((x, y))
    
    # treatment -> Y (treatment affects outcome)
    for y in Y:
        edges.append(('treatment', y))
    
    G.add_edges_from(edges)
    return G

# Load data
df = pd.read_pickle("/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/df_week3_OLS.pkl")

# Filter to only rows with observed outcome
df = df[df[Y[0]].notna()].copy()
print(f"Using sample size: {len(df)}\n")

# Create graph once (reuse for all comparisons)
causal_graph = create_simple_graph()

# Store results
results = {}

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
    
    # Create the CausalModel
    model = CausalModel(
        data=df_subset,
        treatment='treatment',
        outcome=Y[0],
        common_causes=C + X,
        graph=causal_graph
    )
    
    # Identify the causal effect
    identified_estimand = model.identify_effect(
        proceed_when_unidentifiable=True
    )
    
    # Estimate the causal effect
    ipw_ate_estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.propensity_score_weighting",
        target_units="ate",
        method_params={"weighting_scheme": "ips_weight"},
        control_value=0,
        treatment_value=1
    )
    # --- store estimate for this arm ---
    results[f"{treatment_arm} vs {T_control}"] = float(ipw_ate_estimate.value)
    


        
    # Extract propensity scores and treatment from the DoWhy model data
    prop_df = model._data[['treatment']].copy()  # Changed to 'treatment'
    prop_df['propensity_score'] = ipw_ate_estimate.propensity_scores 
    treated = prop_df[prop_df['treatment'] == 1]['propensity_score']  # Changed condition
    control = prop_df[prop_df['treatment'] == 0]['propensity_score']  # Changed condition
    
    # --- store n's ---
    Tvec = df_subset['treatment'].to_numpy()
    Yvec = df_subset[Y[0]].to_numpy()
    n_treat = int(Tvec.sum())
    n_ctrl  = int((1 - Tvec).sum())

    # --- bootstrap 95% CI for the IPW ATE (reuse fitted PS) ---
    ps_all = prop_df['propensity_score'].to_numpy()
    w_t = Tvec / ps_all
    w_c = (1 - Tvec) / (1 - ps_all)

    def ipw_ate_from(wt, wc, y):
        num_t, den_t = (wt * y).sum(), wt.sum()
        num_c, den_c = (wc * y).sum(), wc.sum()
        return (num_t / den_t) - (num_c / den_c)

    B = 500  # adjust if desired
    boot = np.empty(B)
    rng = np.random.default_rng(42)
    n = len(Yvec)
    for b in range(B):
        idx = rng.integers(0, n, n)
        boot[b] = ipw_ate_from(w_t[idx], w_c[idx], Yvec[idx])

    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    # --- store in results dict ---
    comp_key = f"{treatment_arm} vs {T_control}"
    results[comp_key] = {
        "IPW_ATE": float(ipw_ate_estimate.value),
        "CI_low": float(ci_low),
        "CI_high": float(ci_high),
        "n_treat": n_treat,
        "n_ctrl": n_ctrl,
        }
    
    # --- Data-driven bins and x-limits (REPLACE your fixed bins line with this) ---
    ps_all = np.concatenate([treated.to_numpy(), control.to_numpy()])
    lo = np.nanmin(ps_all)
    hi = np.nanmax(ps_all)
    # pad slightly and clip to [0,1]
    lo = max(0.0, lo - 0.02)
    hi = min(1.0, hi + 0.02)
    bins = np.linspace(lo, hi, 55)

    
    
    # Compute histogram counts manually
    treated_counts, _ = np.histogram(treated, bins=bins, density=True)
    control_counts, _ = np.histogram(control, bins=bins, density=True)
    
    # Compute bin centers for plotting
    bin_centers = 0.5 * (bins[1:] + bins[:-1])
    
    plt.figure(figsize=(9, 5))
    plt.xlim(bins[0], bins[-1])

    
    # Plot treated (positive direction)
    plt.bar(bin_centers, treated_counts, width=np.diff(bins),
            align='center', color='royalblue', alpha=0.6, label='Treated')
    
    # Plot control (negative direction, mirrored)
    plt.bar(bin_centers, -control_counts, width=np.diff(bins),
            align='center', color='salmon', alpha=0.6, label='Control')
    
    # Format the y-axis: positive labels for both sides
    plt.yticks(
        plt.yticks()[0], 
        [str(abs(int(y))) if y != 0 else '0' for y in plt.yticks()[0]]
    )
    
    # Add reference line and labels
    plt.axhline(0, color='black', linewidth=0.8)
    plt.title(f'Positivity Check: {treatment_arm} vs {T_control}')  # More specific title
    plt.xlabel('Propensity Score')
    plt.ylabel('Density (Control (-)  |  Treated (+) )')
    plt.legend(loc='upper right')
    plt.tight_layout()
    
    # --- save plot as PDF ---
    plt.savefig(f"positivity_{treatment_arm}_vs_{T_control}.pdf", format="pdf", bbox_inches="tight")

    plt.show()    
    
    
est_table = (
    pd.DataFrame(
        {"Comparison": list(results.keys()),
         "IPW_ATE":    list(results.values())}
    )
)

# show nicely and save

est_table = (
    pd.DataFrame.from_dict(results, orient="index")
      .reset_index().rename(columns={"index": "Comparison"})
      [["Comparison", "IPW_ATE", "CI_low", "CI_high", "n_treat", "n_ctrl"]]
)

# Round for display and CSV
print(est_table.to_string(index=False,
                          formatters={"IPW_ATE": "{:.4f}".format,
                                      "CI_low":  "{:.4f}".format,
                                      "CI_high": "{:.4f}".format}))
est_table.to_csv("ipw_ate_estimates_by_arm.csv", index=False, float_format="%.4f")
    
    
    
    
    
    
    
    