#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 30 11:10:36 2025

@author: victorpoulin-therrien
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

df = pd.read_pickle("/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/df_week3_OLS.pkl")

outcome = [
    "an_ew_any_deliveries_ab_s7q4",
]

Y = df[outcome].copy()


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
    #arm_10_only as default dummy (pure control)
    "arm_free_only","arm_villf", "arm_vill10",
    "arm_indivf", "arm_indiv10"
]

T = df[arms].copy()

prov_effects = [
    # BALE as default dummy
    "prov_BOULKIEMDE", "prov_COMOE", "prov_GANZOURGOU", "prov_GNAGNA",
    "prov_GOURMA", "prov_HOUET", "prov_KOMONDJARI", "prov_KOURITENGA",
    "prov_KOURWEOGO", "prov_MOUHOUN", "prov_NAMENTENGA", "prov_NAYALA",
    "prov_OUBRITENGA", "prov_PASSORE", "prov_SANGUIE", "prov_SANMATENGA",
    "prov_TUY", "prov_YATENGA", "prov_ZONDOMA"
]

F = df[prov_effects].copy()


# 0) Design matrix with intercept
design = pd.concat([X, T, F], axis=1)


# Drop rows with missing outcomes
valid_idx = Y.notna().values.ravel()
Y_clean = Y[valid_idx].values.ravel()
design_clean = design[valid_idx].reset_index(drop=True)

# Define coefficient subset for plotting
treatment_vars = arms
selected_covariates = [
    "an_ew_pregnancies_before_BL_b", 
    "an_bw_modern_cmeth_curr_s11q5_b", 
    "an_bw_s8q1_childdesired_b",
    "bh_s4q8_childdesired_b", 
    "an_bw_s3q5_age_b", 
    "an_agegap_b",
    "an_bw_polygamous_b", 
    "bw_s3q6_schoolyn_b", 
    "bw_children_died_yn_b", 
    "bw_s2q19a_radioyn_b"
]

# Clean labels for plotting
label_mapping = {
    "arm_free_only": "Free Only",
    "arm_villf": "Village Free", 
    "arm_vill10": "Village 10%",
    "arm_indivf": "Individual Free",
    "arm_indiv10": "Individual 10%",
    "an_ew_pregnancies_before_BL_b": "Prior Pregnancies",
    "an_bw_modern_cmeth_curr_s11q5_b": "Modern Contraception",
    "an_bw_s8q1_childdesired_b": "Child Desired (Wife)",
    "bh_s4q8_childdesired_b": "Child Desired (Husband)",
    "an_bw_s3q5_age_b": "Age",
    "an_agegap_b": "Age Gap",
    "an_bw_polygamous_b": "Polygamous",
    "bw_s3q6_schoolyn_b": "School Attendance",
    "bw_children_died_yn_b": "Child Mortality",
    "bw_s2q19a_radioyn_b": "Radio Access"
}

# Get indices for plotting
treatment_indices = [design_clean.columns.get_loc(col) for col in treatment_vars if col in design_clean.columns]
covariate_indices = [design_clean.columns.get_loc(col) for col in selected_covariates if col in design_clean.columns]
treatment_labels = [label_mapping.get(col, col) for col in treatment_vars if col in design_clean.columns]
covariate_labels = [label_mapping.get(col, col) for col in selected_covariates if col in design_clean.columns]

# Colors for plotting
treatment_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
covariate_color = '#666666'

# Define C values (C = 1/lambda in sklearn) - wider range for stronger regularization
n_Cs = 30
lambdas = np.logspace(-2, 5, n_Cs)  # Extended to larger lambda (smaller C) for more regularization
Cs = 1 / lambdas  # Convert lambda to C
# IMPORTANT: Cs is now in DESCENDING order, so sort it ascending
Cs = np.sort(Cs)  # Now sorted ascending: smallest C (strongest reg) to largest C (weakest reg)
lambdas = 1 / Cs  # Recompute lambdas to match sorted Cs

# Verify Cs is sorted ascending (smallest to largest)
assert np.all(np.diff(Cs) > 0), "Cs must be sorted in ascending order!"
print(f"C range: {Cs[0]:.2e} (strongest reg) to {Cs[-1]:.2e} (weakest reg)")
print(f"λ range: {lambdas[0]:.2e} (strongest reg) to {lambdas[-1]:.2e} (weakest reg)")

# ==================== L2 (RIDGE) LOGISTIC REGRESSION ====================
print("\nFitting L2 (Ridge) with LogisticRegressionCV...")

# Create pipeline with CV
ridge_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegressionCV(
        Cs=Cs,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        penalty='l2',
        scoring='neg_log_loss',
        solver='lbfgs',  # Faster for L2
        max_iter=5000,  # Increased for better convergence
        n_jobs=-1,
        random_state=42
    ))
])

# Fit the pipeline
ridge_pipe.fit(design_clean, Y_clean)

# Extract results
ridge_cv = ridge_pipe.named_steps['logreg']
ridge_scores_mean = -ridge_cv.scores_[1].mean(axis=0)  # Negative log-loss for class 1
ridge_scores_se = ridge_cv.scores_[1].std(axis=0) / np.sqrt(5)

# Optimal C and 1-SE rule
optimal_ridge_idx = np.argmin(ridge_scores_mean)
optimal_ridge_C = Cs[optimal_ridge_idx]
optimal_ridge_score = ridge_scores_mean[optimal_ridge_idx]
optimal_ridge_se = ridge_scores_se[optimal_ridge_idx]

# 1-SE rule: MOST regularized (smallest C = largest λ) within 1 SE
one_se_threshold = optimal_ridge_score + optimal_ridge_se
# Find all Cs where score is within threshold
valid_C_mask = ridge_scores_mean <= one_se_threshold

if valid_C_mask.any():
    # Get indices where condition is met
    valid_indices = np.where(valid_C_mask)[0]
    # Select the SMALLEST C (LARGEST lambda) = MOST regularized
    # Since Cs is sorted ascending, the first valid index has smallest C
    one_se_ridge_idx = valid_indices[0]
else:
    one_se_ridge_idx = optimal_ridge_idx
one_se_ridge_C = Cs[one_se_ridge_idx]

# Verify: 1-SE lambda should be >= optimal lambda
print(f"Ridge: λ_min = {1/optimal_ridge_C:.2e}, λ_1SE = {1/one_se_ridge_C:.2e}")
print(f"  Check: λ_1SE >= λ_min? {1/one_se_ridge_C >= 1/optimal_ridge_C}")

# Coefficient paths (for visualization only - fitted on full standardized data)
print("Computing Ridge coefficient paths...")
scaler_full = StandardScaler()
X_scaled_full = scaler_full.fit_transform(design_clean)

ridge_coefs = []
for C in Cs:
    lr_ridge = LogisticRegression(C=C, penalty='l2', solver='lbfgs', 
                                  max_iter=5000, random_state=42)
    lr_ridge.fit(X_scaled_full, Y_clean)
    ridge_coefs.append(lr_ridge.coef_[0])
ridge_coefs = np.array(ridge_coefs)

# ==================== L1 (LASSO) LOGISTIC REGRESSION ====================
print("\nFitting L1 (LASSO) with LogisticRegressionCV...")

# Create pipeline with CV
lasso_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegressionCV(
        Cs=Cs,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        penalty='l1',
        scoring='neg_log_loss',
        solver='saga',  # Required for L1
        max_iter=5000,  # Increased for better convergence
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

# Optimal C and 1-SE rule
optimal_lasso_idx = np.argmin(lasso_scores_mean)
optimal_lasso_C = lasso_cv.C_[0]
optimal_lasso_score = lasso_scores_mean[optimal_lasso_idx]
optimal_lasso_se = lasso_scores_se[optimal_lasso_idx]

# 1-SE rule: MOST regularized (smallest C = largest λ) within 1 SE
one_se_threshold = optimal_lasso_score + optimal_lasso_se
# Find all Cs where score is within threshold
valid_C_mask = lasso_scores_mean <= one_se_threshold

if valid_C_mask.any():
    # Get indices where condition is met
    valid_indices = np.where(valid_C_mask)[0]
    # Select the SMALLEST C (LARGEST lambda) = MOST regularized
    # Since Cs is sorted ascending, the first valid index has smallest C
    one_se_lasso_idx = valid_indices[0]
else:
    one_se_lasso_idx = optimal_lasso_idx
one_se_lasso_C = Cs[one_se_lasso_idx]

# Verify: 1-SE lambda should be >= optimal lambda
print(f"LASSO: λ_min = {1/optimal_lasso_C:.2e}, λ_1SE = {1/one_se_lasso_C:.2e}")
print(f"  Check: λ_1SE >= λ_min? {1/one_se_lasso_C >= 1/optimal_lasso_C}")

# Coefficient paths with warm starts
print("Computing LASSO coefficient paths...")
lasso_coefs = []
prev_model = None

for C in Cs:
    if prev_model is not None:
        # Use previous model as warm start
        lr_lasso = LogisticRegression(C=C, penalty='l1', solver='saga',
                                      max_iter=5000, warm_start=True, random_state=42)
        lr_lasso.coef_ = prev_model.coef_.copy()
        lr_lasso.intercept_ = prev_model.intercept_.copy()
        lr_lasso.classes_ = prev_model.classes_
        lr_lasso.n_iter_ = np.array([prev_model.n_iter_[0]])
    else:
        # First iteration - no warm start
        lr_lasso = LogisticRegression(C=C, penalty='l1', solver='saga',
                                      max_iter=5000, random_state=42)
    
    lr_lasso.fit(X_scaled_full, Y_clean)
    lasso_coefs.append(lr_lasso.coef_[0].copy())
    prev_model = lr_lasso
    
lasso_coefs = np.array(lasso_coefs)

# ==================== PLOTTING ====================
print("\nCreating plots...")

# Figure 1: Ridge Coefficient Path
fig1, ax1 = plt.subplots(figsize=(12, 7))

for idx, label, color in zip(treatment_indices, treatment_labels, treatment_colors):
    ax1.plot(np.log10(lambdas), ridge_coefs[:, idx], 
             label=label, color=color, linewidth=2.5, linestyle='-')

for idx, label in zip(covariate_indices, covariate_labels):
    ax1.plot(np.log10(lambdas), ridge_coefs[:, idx], 
             label=label, color=covariate_color, linewidth=1.2, linestyle='--', alpha=0.5)

ax1.axvline(x=np.log10(1/optimal_ridge_C), color='red', linestyle='-', 
            linewidth=1.5, alpha=0.7, label=f'λ_min = {1/optimal_ridge_C:.2e}')
ax1.axvline(x=np.log10(1/one_se_ridge_C), color='darkred', linestyle='--', 
            linewidth=1.5, alpha=0.7, label=f'λ_1SE = {1/one_se_ridge_C:.2e}')

ax1.set_xlabel('log₁₀(λ)', fontsize=12)
ax1.set_ylabel('Coefficient Value', fontsize=12)
ax1.set_title('L2 (Ridge) Logistic Regression Coefficient Paths', fontsize=14, fontweight='bold')
ax1.text(0.02, 0.98, 'Full data (visualization only)', transform=ax1.transAxes, 
         fontsize=9, va='top', style='italic', alpha=0.7)
ax1.grid(True, alpha=0.3)
ax1.axhline(y=0, color='black', linewidth=0.5)
ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2, fontsize=9)
plt.tight_layout()

# Figure 2: Ridge CV
fig2, ax2 = plt.subplots(figsize=(10, 6))

ax2.plot(np.log10(lambdas), ridge_scores_mean, color='#2166ac', linewidth=2)
ax2.fill_between(np.log10(lambdas), 
                  ridge_scores_mean - ridge_scores_se, 
                  ridge_scores_mean + ridge_scores_se,
                  color='#2166ac', alpha=0.2)

ax2.axvline(x=np.log10(1/optimal_ridge_C), color='red', linestyle='-', 
            linewidth=2, label=f'λ_min = {1/optimal_ridge_C:.2e}')
ax2.axvline(x=np.log10(1/one_se_ridge_C), color='darkred', linestyle='--', 
            linewidth=2, label=f'λ_1SE = {1/one_se_ridge_C:.2e}')

ax2.set_xlabel('log₁₀(λ)', fontsize=12)
ax2.set_ylabel('Cross-Validation Log-Loss', fontsize=12)
ax2.set_title('L2 (Ridge) Cross-Validation', fontsize=14, fontweight='bold')
ax2.text(0.98, 0.02, '5-fold Stratified CV', transform=ax2.transAxes, fontsize=10, 
         ha='right', va='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax2.legend(loc='upper left')
ax2.grid(True, alpha=0.3)
plt.tight_layout()

# Figure 3: LASSO Coefficient Path
fig3, ax3 = plt.subplots(figsize=(12, 7))

for idx, label, color in zip(treatment_indices, treatment_labels, treatment_colors):
    ax3.plot(np.log10(lambdas), lasso_coefs[:, idx], 
             label=label, color=color, linewidth=2.5, linestyle='-')

for idx, label in zip(covariate_indices, covariate_labels):
    ax3.plot(np.log10(lambdas), lasso_coefs[:, idx], 
             label=label, color=covariate_color, linewidth=1.2, linestyle='--', alpha=0.5)

# Don't restrict x-axis - show full range like Ridge
ax3.axvline(x=np.log10(1/optimal_lasso_C), color='red', linestyle='-', 
            linewidth=1.5, alpha=0.7, label=f'λ_min = {1/optimal_lasso_C:.2e}')
ax3.axvline(x=np.log10(1/one_se_lasso_C), color='darkred', linestyle='--', 
            linewidth=1.5, alpha=0.7, label=f'λ_1SE = {1/one_se_lasso_C:.2e}')

ax3.set_xlabel('log₁₀(λ)', fontsize=12)
ax3.set_ylabel('Coefficient Value', fontsize=12)
ax3.set_title('L1 (LASSO) Logistic Regression Coefficient Paths', fontsize=14, fontweight='bold')
ax3.text(0.02, 0.98, 'Full data (visualization only)', transform=ax3.transAxes, 
         fontsize=9, va='top', style='italic', alpha=0.7)
ax3.grid(True, alpha=0.3)
ax3.axhline(y=0, color='black', linewidth=0.5)
ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2, fontsize=9)
plt.tight_layout()

# Figure 4: LASSO CV
fig4, ax4 = plt.subplots(figsize=(10, 6))

ax4.plot(np.log10(lambdas), lasso_scores_mean, color='#2166ac', linewidth=2)
ax4.fill_between(np.log10(lambdas), 
                  lasso_scores_mean - lasso_scores_se, 
                  lasso_scores_mean + lasso_scores_se,
                  color='#2166ac', alpha=0.2)

# Don't restrict x-axis - show full range like Ridge
ax4.axvline(x=np.log10(1/optimal_lasso_C), color='red', linestyle='-', 
            linewidth=2, label=f'λ_min = {1/optimal_lasso_C:.2e}')
ax4.axvline(x=np.log10(1/one_se_lasso_C), color='darkred', linestyle='--', 
            linewidth=2, label=f'λ_1SE = {1/one_se_lasso_C:.2e}')

ax4.set_xlabel('log₁₀(λ)', fontsize=12)
ax4.set_ylabel('Cross-Validation Log-Loss', fontsize=12)
ax4.set_title('L1 (LASSO) Cross-Validation', fontsize=14, fontweight='bold')
ax4.text(0.98, 0.02, '5-fold Stratified CV', transform=ax4.transAxes, fontsize=10, 
         ha='right', va='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax4.legend(loc='upper left')
ax4.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()

# Print results
print(f"\n=== RESULTS ===")
print(f"Optimal Ridge λ: {1/optimal_ridge_C:.4e} (Log-loss: {optimal_ridge_score:.4f})")
print(f"Ridge 1-SE λ: {1/one_se_ridge_C:.4e} (Log-loss: {ridge_scores_mean[one_se_ridge_idx]:.4f})")
print(f"\nOptimal LASSO λ: {1/optimal_lasso_C:.4e} (Log-loss: {optimal_lasso_score:.4f})")
print(f"LASSO 1-SE λ: {1/one_se_lasso_C:.4e} (Log-loss: {lasso_scores_mean[one_se_lasso_idx]:.4f})")

# Count non-zero coefficients for LASSO
lasso_1se = LogisticRegression(C=one_se_lasso_C, penalty='l1', solver='saga', 
                                max_iter=5000, random_state=42)
lasso_1se.fit(X_scaled_full, Y_clean)
n_nonzero = np.sum(lasso_1se.coef_[0] != 0)
print(f"\nLASSO (1-SE) selected {n_nonzero}/{design_clean.shape[1]} features")

# Save figures as PDFs
fig1.savefig('ridge_coefficient_paths.pdf', bbox_inches='tight', dpi=300)
fig2.savefig('ridge_cross_validation.pdf', bbox_inches='tight', dpi=300)
fig3.savefig('lasso_coefficient_paths.pdf', bbox_inches='tight', dpi=300)
fig4.savefig('lasso_cross_validation.pdf', bbox_inches='tight', dpi=300)
print("\nFigures saved as PDFs in current directory")


# For λ_min LASSO model
print(f"λ_min features retained: {list(design_clean.columns[lasso_cv.coef_[0] != 0])}")

# For λ_1SE LASSO model (need to refit with 1-SE C)
lasso_1se_check = LogisticRegression(C=one_se_lasso_C, penalty='l1', solver='saga', max_iter=5000, random_state=42).fit(scaler_full.fit_transform(design_clean), Y_clean)
print(f"λ_1SE features retained: {list(design_clean.columns[lasso_1se_check.coef_[0] != 0])}")



