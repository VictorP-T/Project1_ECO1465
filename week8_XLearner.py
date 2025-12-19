#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov  2 19:44:08 2025

@author: victorpoulin-therrien
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov  2 16:24:31 2025

@author: victorpoulin-therrien
"""

import os
import dowhy
from dowhy import CausalModel
import pandas as pd
import networkx as nx
from networkx.drawing.nx_pydot import to_pydot
import numpy as np
from lightgbm import LGBMRegressor
import matplotlib.pyplot as plt
from tqdm import tqdm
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

T_treatment_focus = ["arm_free_only", "arm_indiv10"]

# Control arm
T_control = "arm_10_only"

C = [
    "prov_BOULKIEMDE", "prov_COMOE", "prov_GANZOURGOU", "prov_GNAGNA",
    "prov_GOURMA", "prov_HOUET", "prov_KOMONDJARI", "prov_KOURITENGA",
    "prov_KOURWEOGO", "prov_MOUHOUN", "prov_NAMENTENGA", "prov_NAYALA",
    "prov_OUBRITENGA", "prov_PASSORE", "prov_SANGUIE", "prov_SANMATENGA",
    "prov_TUY", "prov_YATENGA", "prov_ZONDOMA", "prov_BALE"
]

def make_subgroups_custom(d):
    d = d.copy()

    # AGE: 18–38 in your sample
    age = pd.to_numeric(d["an_bw_s3q5_age_b"], errors="coerce")
    d["g_age"] = pd.cut(
        age,
        bins=[17, 22, 26, 30, 34, 38],
        labels=["18–22", "23–26", "27–30", "31–34", "35–38"],
        include_lowest=True
    )

    # PRIOR PREGNANCIES: 0–12
    preg = pd.to_numeric(d["an_ew_pregnancies_before_BL_b"], errors="coerce")
    d["g_preg"] = pd.cut(
        preg,
        bins=[-1, 1, 3, 5, 99],
        labels=["0–1", "2–3", "4–5", "6+"],
        include_lowest=True
    )

    # DESIRED CHILDREN: treat 0 as special (big mass), then bin the rest
    des = pd.to_numeric(d["an_bw_s8q1_childdesired_b"], errors="coerce")
    g = pd.Series(np.nan, index=d.index, dtype="object")
    g.loc[des == 0] = "0"
    g.loc[(des >= 1) & (des <= 4)] = "1–4"
    g.loc[(des >= 5) & (des <= 6)] = "5–6"
    g.loc[(des >= 7) & (des <= 8)] = "7–8"
    g.loc[des >= 9] = "9+"
    d["g_desired"] = pd.Categorical(g, categories=["0", "1–4", "5–6", "7–8", "9+"], ordered=True)

    return d

def subgroup_mean_ci(d, group_col, cate_col="cate"):
    """
    95% CI for subgroup mean CATE: mean ± 1.96 * sd/sqrt(n)
    (CI for mean of estimated CATEs within subgroup; clean for plots.)
    """
    rows = []
    for g, sub in d.groupby(group_col, dropna=True):
        x = sub[cate_col].astype(float).values
        n = len(x)
        mu = np.mean(x)
        sd = np.std(x, ddof=1) if n > 1 else 0.0
        se = sd / np.sqrt(n) if n > 0 else np.nan
        lo = mu - 1.96 * se
        hi = mu + 1.96 * se
        rows.append({"group": str(g), "N": n, "mean_cate": mu, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)

def overlay_ci_plot(tab1, tab2, label1, label2, title, xlabel):
    """
    Overlay two subgroup mean CATE series with 95% CI error bars on the same axis.
    Assumes both tables have columns: group, mean_cate, ci_low, ci_high.
    """
    # Align on common groups (intersection) to avoid key errors
    g1 = tab1["group"].tolist()
    g2 = set(tab2["group"].tolist())
    groups = [g for g in g1 if g in g2]

    tab1a = tab1.set_index("group").loc[groups].reset_index()
    tab2a = tab2.set_index("group").loc[groups].reset_index()

    x = np.arange(len(groups))
    off = 0.12

    y1 = tab1a["mean_cate"].values
    y1err = np.vstack([y1 - tab1a["ci_low"].values, tab1a["ci_high"].values - y1])

    y2 = tab2a["mean_cate"].values
    y2err = np.vstack([y2 - tab2a["ci_low"].values, tab2a["ci_high"].values - y2])

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.errorbar(x - off, y1, yerr=y1err, fmt="o", capsize=4, label=label1)
    ax.errorbar(x + off, y2, yerr=y2err, fmt="o", capsize=4, label=label2)

    plt.axhline(0, linewidth=1)
    plt.xticks(x, groups)
    plt.xlabel(xlabel)
    plt.ylabel("CATE (ITT on births)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    return fig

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
# Convert to GML string
causal_graph_gml = '\n'.join(nx.generate_gml(causal_graph))

results = {}  # (arm, dim) -> subgroup table

for treatment_arm in T_treatment_focus:
    print(f"\n{'='*70}")
    print(f"X-learner: {treatment_arm} vs {T_control}")
    print(f"{'='*70}")

    # Subset to arm vs control
    df_subset = df[(df[treatment_arm] == 1) | (df[T_control] == 1)].copy()
    df_subset["treatment"] = df_subset[treatment_arm].astype(int)

    print(f"Sample size: {len(df_subset)}")
    print(f"Treated: {df_subset['treatment'].sum()}")
    print(f"Control: {(df_subset['treatment']==0).sum()}")

    # DoWhy + EconML XLearner
    model = CausalModel(
        data=df_subset,
        treatment="treatment",
        outcome=Y[0],
        graph=causal_graph_gml
    )
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)

    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.econml.metalearners.XLearner",
        target_units="ate",
        method_params={
            "init_params": {
                "models": [
                    LGBMRegressor(n_estimators=50, max_depth=10, random_state=42),
                    LGBMRegressor(n_estimators=50, max_depth=10, random_state=42),
                ],
                "cate_models": [
                    LGBMRegressor(n_estimators=50, max_depth=10, random_state=42),
                    LGBMRegressor(n_estimators=50, max_depth=10, random_state=42),
                ],
            },
            "fit_params": {}
        }
    )

    print("ATE (DoWhy estimate.value):", estimate.value)

    # Attach CATEs
    cate = np.asarray(estimate.cate_estimates).reshape(-1)
    df_subset = df_subset.reset_index(drop=True).copy()
    df_subset["cate"] = cate

    print(f"Mean(CATE): {df_subset['cate'].mean():.4f} | SD(CATE): {df_subset['cate'].std():.4f} "
          f"| min: {df_subset['cate'].min():.4f} | max: {df_subset['cate'].max():.4f}")

    # Create bins
    df_subset = make_subgroups_custom(df_subset)

    # Group-size sanity checks
    print("\nGroup sizes:")
    print("Age bins:\n", df_subset["g_age"].value_counts(dropna=False))
    print("Preg bins:\n", df_subset["g_preg"].value_counts(dropna=False))
    print("Desired bins:\n", df_subset["g_desired"].value_counts(dropna=False))

    # Subgroup tables
    tab_age = subgroup_mean_ci(df_subset.dropna(subset=["g_age"]), "g_age", cate_col="cate")
    tab_preg = subgroup_mean_ci(df_subset.dropna(subset=["g_preg"]), "g_preg", cate_col="cate")
    tab_des = subgroup_mean_ci(df_subset.dropna(subset=["g_desired"]), "g_desired", cate_col="cate")

    # Save CSVs (optional but useful)
    tab_age.to_csv(f"xlearner_subgroup_age_{treatment_arm}.csv", index=False)
    tab_preg.to_csv(f"xlearner_subgroup_preg_{treatment_arm}.csv", index=False)
    tab_des.to_csv(f"xlearner_subgroup_desired_{treatment_arm}.csv", index=False)

    # Store for overlay plots
    results[(treatment_arm, "age")] = tab_age
    results[(treatment_arm, "preg")] = tab_preg
    results[(treatment_arm, "des")] = tab_des


# ----------------------------
# OVERLAY PLOTS (3 total) — both arms on same figure
# ----------------------------
outdir = "figures_part9"
os.makedirs(outdir, exist_ok=True)

label_free = "Free only"
label_ind  = "Indiv+10%"

overlay_ci_plot(
    results[("arm_free_only", "age")],
    results[("arm_indiv10", "age")],
    label1=label_free,
    label2=label_ind,
    title="CATE heterogeneity by age group",
    xlabel="Age"
)
plt.savefig(f"{outdir}/cate_age_overlay.pdf", bbox_inches="tight")
plt.close()

overlay_ci_plot(
    results[("arm_free_only", "preg")],
    results[("arm_indiv10", "preg")],
    label1=label_free,
    label2=label_ind,
    title="CATE heterogeneity by prior pregnancies",
    xlabel="Pregnancies"
)
plt.savefig(f"{outdir}/cate_preg_overlay.pdf", bbox_inches="tight")
plt.close()

overlay_ci_plot(
    results[("arm_free_only", "des")],
    results[("arm_indiv10", "des")],
    label1=label_free,
    label2=label_ind,
    title="CATE heterogeneity by desired # of children",
    xlabel="Children"
)
plt.savefig(f"{outdir}/cate_desired_overlay.pdf", bbox_inches="tight")
plt.close()

