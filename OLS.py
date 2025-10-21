#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 23 13:51:21 2025

@author: victorpoulin-therrien
"""

import pandas as pd
import statsmodels.api as sm


df = pd.read_pickle("/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/df_week3_OLS.pkl")

outcomes = [
    "an_ew_any_deliveries_ab_s7q4",
    "an_ew_at_least_1preg_ab",
    "an_ew_contra_modern_lst3y",
    "an_ew_coupon_use_s15q7"
]

Y = df[outcomes].copy()


covariates = [
    #Baseline controls
    "an_ew_pregnancies_before_BL_b", "an_bw_modern_cmeth_curr_s11q5_b", "an_bw_s8q1_childdesired_b",
    "bh_s4q8_childdesired_b", "an_bw_u5mortality_s9q4_b", "an_bw_s13q1_QQtradeoff_b",
    "an_bw_s13q2_nonorms_b", "an_bw_s13q3_proFP_b", "an_bh_s11q1_QQtradeoff_b",
    "an_bh_s11q2_nonorms_b", "an_bh_s11q3_proFP_b",
    
    # Baseline controls missing dummies
    "m_an_ew_pregnancies_before_BL", "m_an_bw_modern_cmeth_curr_s11q5", "m_an_bw_s8q1_childdesired",
    "m_bh_s4q8_childdesired", "m_an_bw_u5mortality_s9q4", "m_an_bw_s13q1_QQtradeoff",
    "m_an_bw_s13q2_nonorms", "m_an_bw_s13q3_proFP", "m_an_bh_s11q1_QQtradeoff",
    "m_an_bh_s11q2_nonorms", "m_an_bh_s11q3_proFP",
    
    # Other controls
    "an_bw_s3q5_age_b", "bh_survey_complete_b", "an_agegap_b",
    "an_bw_polygamous_b", "bw_s3q6_schoolyn_b", "bw_children_died_yn_b", "bw_s2q19a_radioyn_b",
    "DMI_commune_b", "DMI_active_b",
    
    # Other controls missing dummies
    "m_an_bw_s3q5_age", "m_bh_survey_complete", "m_an_agegap",
    "m_an_bw_polygamous",
    "m_DMI_commune", "m_DMI_active", "m_bw_s3q6_schoolyn", "m_bw_children_died_yn", "m_bw_s2q19a_radioyn",
    
    # Endline (no missing values)
    "TELEPHONIQUE_endline"
]


X = df[covariates].copy()

arms = [
    #arm_10_only as default (pure control)
    "arm_free_only","arm_villf", "arm_vill10",
    "arm_indivf", "arm_indiv10"
]

T = df[arms].copy()

prov_effects = [
    # BALE as default
    "prov_BOULKIEMDE", "prov_COMOE", "prov_GANZOURGOU", "prov_GNAGNA",
    "prov_GOURMA", "prov_HOUET", "prov_KOMONDJARI", "prov_KOURITENGA",
    "prov_KOURWEOGO", "prov_MOUHOUN", "prov_NAMENTENGA", "prov_NAYALA",
    "prov_OUBRITENGA", "prov_PASSORE", "prov_SANGUIE", "prov_SANMATENGA",
    "prov_TUY", "prov_YATENGA", "prov_ZONDOMA"
]

F = df[prov_effects].copy()


# 0) Design matrix with intercept
design = pd.concat([X, T, F], axis=1)
design = sm.add_constant(design, has_constant="add")

# 1) Run one OLS per outcome
results = {}
for y in outcomes:
    y_vec = df[y]
    mask = y_vec.notna()                  # drop rows where THIS outcome is missing
    y_sub = y_vec.loc[mask]
    X_sub = design.loc[mask]

    model = sm.OLS(y_sub, X_sub, missing="drop")
    res = model.fit()                     
    results[y] = res

# 2) Quick peek at coefficient tables
for y, res in results.items():
    print(f"\n=== OLS: {y} ===")
    print(res.summary().tables[1])


# === 1) Give friendly display names (edit these) ===
display_outcome = {
    "an_ew_any_deliveries_ab_s7q4": "Any live birth since baseline",
    "an_ew_at_least_1preg_ab":      "Any pregnancy since baseline",
    "an_ew_contra_modern_lst3y":    "Used contraception in last 3 years",
    "an_ew_coupon_use_s15q7":       "Used the subsidy voucher",
}

display_arm = {
    "arm_free_only": "Free voucher only",
    "arm_villf":     "Free and village interventions",
    "arm_vill10":    "10% and village interventions",
    "arm_indivf":    "Free and individual interventions",
    "arm_indiv10":   "10% and individual interventions",
}

# (Optional) custom order for columns/rows
out_cols = [display_outcome[o] for o in outcomes]
row_arms = [display_arm[a] for a in arms]

# === 2) Tiny helpers ===
def _stars(p): return "***" if p<0.01 else "**" if p<0.05 else "*" if p<0.1 else ""
def _cell(coef, se, p): return f"\\makecell{{{coef:.3f}{_stars(p)}\\\\({se:.3f})}}"

# === 3) Build LaTeX with display names ===
import pandas as pd

def latex_treat_table_pretty(results: dict, arms_raw: list[str], outcomes_raw: list[str],
                             display_arm: dict, display_outcome: dict, filename: str|None=None):
    body = {}
    Ns, R2s = {}, {}
    for y in outcomes_raw:
        res = results[y]
        Ns[display_outcome[y]]  = int(res.nobs)
        R2s[display_outcome[y]] = res.rsquared
        col = []
        for a in arms_raw:
            if a in res.params.index:
                col.append(_cell(res.params[a], res.bse[a], res.pvalues[a]))
            else:
                col.append("")  # not expected, but safe
        body[display_outcome[y]] = col

    table = pd.DataFrame(body, index=[display_arm[a] for a in arms_raw])
    # add foot rows
    table.loc["N"]   = [f"{Ns[c]:,}" for c in table.columns]
    table.loc["$R^2$"] = [f"{R2s[c]:.3f}" for c in table.columns]

    latex = table.to_latex(
        escape=False,              # keep \makecell and $R^2$
        index=True,
        header=True,
        column_format="l" + "c"*len(table.columns)
    )
    if filename:
        with open(filename, "w") as f:
            f.write(latex)
    return latex

# === 4) Use it ===
latex_code = latex_treat_table_pretty(results, arms, outcomes, display_arm, display_outcome,
                                       filename="ols_treatments_pretty.tex")
print(latex_code)
