#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 29 22:03:48 2025

@author: victorpoulin-therrien
"""

from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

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

model = RandomForestClassifier(
    criterion='entropy',
    max_features=None,
    n_estimators=100, 
    max_depth=5,
    min_samples_leaf=1,
    min_samples_split=2,
    n_jobs=-1
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))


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
        caption="Classification report: Bagging",
        label="tab:clf_report",
        float_format="%.2f",
        column_format="lrrrr", longtable=False
    )
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(latex)
    return latex, df_out

classification_report_latex(y_test, y_pred, path="Bag_report.tex")

param_grid = {
    'criterion': ['gini','entropy','log_loss'],
    'n_estimators': [100, 200, 500],
    'max_depth': [5, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 5],
    'max_features': [None]
}

random_search = RandomizedSearchCV(RandomForestClassifier(),
                                   param_grid, n_jobs=-1,
                                   random_state=42)
random_search.fit(X_train, y_train)

print("Best Parameters:", random_search.best_params_)
print("Best Estimator:", random_search.best_estimator_)


