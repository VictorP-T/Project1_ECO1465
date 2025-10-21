#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 29 20:38:59 2025

@author: victorpoulin-therrien
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import optuna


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
    #include all arms
    "arm_free_only","arm_villf", "arm_vill10",
    "arm_indivf", "arm_indiv10", "arm_10_only"
]

T = df[arms].copy()

prov_effects = [
    # include all provinces
    "prov_BOULKIEMDE", "prov_COMOE", "prov_GANZOURGOU", "prov_GNAGNA",
    "prov_GOURMA", "prov_HOUET", "prov_KOMONDJARI", "prov_KOURITENGA",
    "prov_KOURWEOGO", "prov_MOUHOUN", "prov_NAMENTENGA", "prov_NAYALA",
    "prov_OUBRITENGA", "prov_PASSORE", "prov_SANGUIE", "prov_SANMATENGA",
    "prov_TUY", "prov_YATENGA", "prov_ZONDOMA", "prov_BALE"
]

F = df[prov_effects].copy()

design = pd.concat([X, T, F], axis=1)

valid_idx = Y.notna().values.ravel()
Y_clean = Y[valid_idx].values.ravel()
design_clean = design[valid_idx].reset_index(drop=True)

X = design_clean
y = Y_clean

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def objective(trial):
    param_space = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 250, step=50),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
        'max_depth': trial.suggest_int('max_depth', 3, 7),
    }

    gb_model = GradientBoostingClassifier(**param_space, validation_fraction=0.1, n_iter_no_change=5, random_state=42)
    gb_model.fit(X_train, y_train)
    y_pred = gb_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return 1.0 - accuracy 

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50)

best_params_optuna = study.best_params
best_model_optuna = GradientBoostingClassifier(**best_params_optuna, validation_fraction=0.1, n_iter_no_change=5, random_state=42)
best_model_optuna.fit(X_train, y_train)

y_pred_best_optuna = best_model_optuna.predict(X_test)

accuracy_best_optuna = accuracy_score(y_test, y_pred_best_optuna)
print(f"Best Hyperparameters: {best_params_optuna}")
print(f"Optuna Model Accuracy: {accuracy_best_optuna}")

def classification_report_latex(y_true, y_pred, path=None):
    rep = classification_report(
        y_true, y_pred,
        labels=[0, 1],                              # force order
        target_names=["No birth", "Any births"],    # force names
        output_dict=True, zero_division=0
    )
    df = pd.DataFrame(rep).T

    # drop sklearn's scalar accuracy row (we'll add our own)
    if 'accuracy' in df.index:
        df = df.drop(index='accuracy')

    # tidy columns
    df = df.rename(columns={'f1-score':'f1', 'support':'n'})
    for col in ['precision','recall','f1']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').round(2)
    if 'n' in df.columns:
        df['n'] = df['n'].astype('Int64')

    # one accuracy row, separated by a blank line
    acc = round(accuracy_score(y_true, y_pred), 2)
    blank = pd.DataFrame([{'precision':'', 'recall':'', 'f1':'', 'n':''}], index=[''])
    acc_row = pd.DataFrame([{'precision': acc, 'recall':'', 'f1':'', 'n':''}],
                           index=['Accuracy'])

    df_out = pd.concat([df, blank, acc_row], axis=0)

    latex = df_out.to_latex(
        index=True, escape=False, bold_rows=False,
        caption="Classification report: Gradient Boosting",
        label="tab:clf_report",
        float_format="%.2f",
        column_format="lrrrr", longtable=False
    )
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(latex)
    return latex, df_out

classification_report_latex(y_test, y_pred_best_optuna, path="Boost_report.tex")

