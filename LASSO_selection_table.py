#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Oct 19 18:26:11 2025

@author: victorpoulin-therrien
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 30 11:10:36 2025

@author: victorpoulin-therrien
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

df = pd.read_pickle("/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/df_week3_OLS.pkl")

outcome = ["an_ew_any_deliveries_ab_s7q4"]
Y = df[outcome].copy()

covariates = [
    # Baseline controls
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
    "arm_free_only", "arm_villf", "arm_vill10",
    "arm_indivf", "arm_indiv10"
]

T = df[arms].copy()

prov_effects = [
    "prov_BOULKIEMDE", "prov_COMOE", "prov_GANZOURGOU", "prov_GNAGNA",
    "prov_GOURMA", "prov_HOUET", "prov_KOMONDJARI", "prov_KOURITENGA",
    "prov_KOURWEOGO", "prov_MOUHOUN", "prov_NAMENTENGA", "prov_NAYALA",
    "prov_OUBRITENGA", "prov_PASSORE", "prov_SANGUIE", "prov_SANMATENGA",
    "prov_TUY", "prov_YATENGA", "prov_ZONDOMA"
]

F = df[prov_effects].copy()

# Design matrix
design = pd.concat([X, T, F], axis=1)

# Drop rows with missing outcomes
valid_idx = Y.notna().values.ravel()
Y_clean = Y[valid_idx].values.ravel()
design_clean = design[valid_idx].reset_index(drop=True)

# Define C values (C = 1/lambda)
n_Cs = 30
lambdas = np.logspace(-2, 5, n_Cs)
Cs = 1 / lambdas
Cs = np.sort(Cs)  # Sorted ascending
lambdas = 1 / Cs

# ==================== L1 (LASSO) LOGISTIC REGRESSION ====================
print("Fitting L1 (LASSO) with cross-validation...")

# Create pipeline with CV
lasso_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegressionCV(
        Cs=Cs,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        penalty='l1',
        scoring='neg_log_loss',
        solver='saga',
        max_iter=5000,
        n_jobs=-1,
        random_state=42
    ))
])

# Fit the pipeline
lasso_pipe.fit(design_clean, Y_clean)

# Extract results
lasso_cv = lasso_pipe.named_steps['logreg']
lasso_scores_mean = -lasso_cv.scores_[1].mean(axis=0)
lasso_scores_se = lasso_cv.scores_[1].std(axis=0) / np.sqrt(5)

# Optimal C
optimal_lasso_idx = np.argmin(lasso_scores_mean)
optimal_lasso_C = lasso_cv.C_[0]
optimal_lasso_score = lasso_scores_mean[optimal_lasso_idx]
optimal_lasso_se = lasso_scores_se[optimal_lasso_idx]

# 1-SE rule: Most regularized (smallest C) within 1 SE
one_se_threshold = optimal_lasso_score + optimal_lasso_se
valid_C_mask = lasso_scores_mean <= one_se_threshold

if valid_C_mask.any():
    valid_indices = np.where(valid_C_mask)[0]
    one_se_lasso_idx = valid_indices[0]
else:
    one_se_lasso_idx = optimal_lasso_idx
one_se_lasso_C = Cs[one_se_lasso_idx]

# Fit final model with 1-SE C
scaler_full = StandardScaler()
X_scaled_full = scaler_full.fit_transform(design_clean)
lasso_1se = LogisticRegression(C=one_se_lasso_C, penalty='l1', solver='saga', 
                                max_iter=5000, random_state=42)
lasso_1se.fit(X_scaled_full, Y_clean)

# Get selected variables
selected_mask = lasso_1se.coef_[0] != 0
selected_vars = design_clean.columns[selected_mask].tolist()
selected_coefs = lasso_1se.coef_[0][selected_mask]

# Create results table
results_df = pd.DataFrame({
    'Variable': selected_vars,
    'Coefficient': selected_coefs
})
results_df = results_df.sort_values('Coefficient', key=abs, ascending=False)

# Print results
print(f"\n{'='*60}")
print(f"LASSO Model Selection (1-SE Rule)")
print(f"{'='*60}")
print(f"Optimal λ: {1/optimal_lasso_C:.4e} (Log-loss: {optimal_lasso_score:.4f})")
print(f"1-SE λ: {1/one_se_lasso_C:.4e} (Log-loss: {lasso_scores_mean[one_se_lasso_idx]:.4f})")
print(f"Features selected: {len(selected_vars)}/{design_clean.shape[1]}")
print(f"\n{'='*60}")
print("Selected Variables and Coefficients:")
print(f"{'='*60}")
print(results_df.to_string(index=False))
print(f"{'='*60}")