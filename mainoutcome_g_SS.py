#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 15 18:21:51 2025

@author: victorpoulin-therrien
"""

import pandas as pd
from collections import OrderedDict
df = pd.read_pickle("/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/final_analysis_dataset.pkl")   

# 1) Outcomes (order preserved)
mainoutcome = [
    "an_ew_any_deliveries_ab_s7q4",
    "an_ew_at_least_1preg_ab",
    "an_ew_contra_modern_lst3y",
    "an_ew_contra_mod_dur_lst3yrs",
    "an_ew_coupon_use_s15q7",
]

# 2) Optional labels dict (fill if you have them)
var_labels = {
    "an_ew_any_deliveries_ab_s7q4": "Had a live birth since baseline", 
    "an_ew_at_least_1preg_ab": "Had a pregnancy since baseline",
    "an_ew_contra_modern_lst3y": "Used medical contraception in last 3 years",
    "an_ew_contra_mod_dur_lst3yrs": "Month(s) used modern contraception (last spell of each type) in last 3 years",
    "an_ew_coupon_use_s15q7": "Used IPA subsidy voucher"
}

# 3) Define groups (order preserved)
groups = OrderedDict([
    ("Full subsidy",  df["arm_free_only"] == 1),
    ("10% subsidy only", df["arm_10_only"] == 1),
    ("Full subsidy and village intervention", df["arm_villf"] == 1),
    ("10% subsidy and village intervention", df["arm_vill10"] == 1),
    ("Full subsidy and individual intervention", df["arm_indivf"] == 1),
    ("10% subsidy and individual intervention", df["arm_indiv10"] == 1),
])

def make_grouped_summary_csv(df, vars_list, groups, labels=None, out_csv="summary_mainoutcome_by_group.csv"):
    """
    Pairwise/available-case stats BY GROUP for each variable in vars_list.
    Returns path to CSV with columns: Variable, Label, Group, Mean, SD, Min, Max, N
    """
    rows = []
    for v in vars_list:
        lab = (labels or {}).get(v, v)
        for gname, gmask in groups.items():
            s = df.loc[gmask, v].dropna()     # pairwise non-missing within the group
            N = int(s.shape[0])
            mean = float(s.mean()) if N > 0 else float("nan")
            sd   = float(s.std(ddof=1)) if N > 1 else float("nan")
            rows.append({
                "Variable": v,
                "Label": lab,
                "Group": gname,
                "Mean": mean,
                "SD": sd,
                "N": N,
            })
    out = pd.DataFrame(rows, columns=["Variable", "Label", "Group", "Mean", "SD", "N"])
    out[["Mean", "SD"]] = out[["Mean", "SD"]].round(3)
    out.to_csv(out_csv, index=False)
    return out_csv

# --- Create the CSV ---
csv_path = make_grouped_summary_csv(df, mainoutcome, groups, labels=var_labels, out_csv="summary_mainoutcome_by_group.csv")
print(f"Saved: {csv_path}")
