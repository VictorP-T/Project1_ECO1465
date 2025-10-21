#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 29 21:06:04 2025

@author: victorpoulin-therrien
"""

from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import matplotlib.pyplot as plt
import numpy as np
import eli5
from eli5.sklearn import PermutationImportance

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
    random_state=42,
    criterion='log_loss',
    n_estimators=200, 
    max_depth=20,
    min_samples_leaf=5,
    min_samples_split=5,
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
        caption="Classification report: Random Forest",
        label="tab:clf_report",
        float_format="%.2f",
        column_format="lrrrr", longtable=False
    )
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(latex)
    return latex, df_out

classification_report_latex(y_test, y_pred, path="RF_report.tex")



# importance matrix
importances = model.feature_importances_
indices = np.argsort(importances)[-10:]   # indices of top 5

# --- Pretty names ---
name_map = {
    'an_agegap_b': "Couple's age gap",
    'an_bw_s3q5_age_b': "Wife's age",
    'an_bw_u5mortality_s9q4_b': "Under 5 child mort. rate",
    'an_ew_pregnancies_before_BL_b': "# pregnancies before baseline",
    'an_bw_s8q1_childdesired_b': "Wife's # children desired",
    'bh_s4q8_childdesired_b': "Husband's # children desired",
    'bw_s2q19a_radioyn_b': "Has radio access (y/n)",
    'TELEPHONIQUE_endline': "Endline interview by phone",
    'an_bw_modern_cmeth_curr_s11q5_b': "Currently using medical contraception",
    'an_bw_polygamous_b': "Wife reports husband is polygamous",
    'bw_children_died_yn_b': "Had a child who died (y/n)",
    
}
pretty = [name_map.get(c, c) for c in design_clean.columns[indices]]

# Plot
fig, ax = plt.subplots(figsize=(8, 5))  # create figure + axes
ax.barh(range(len(indices)), importances[indices], align='center')
ax.set_yticks(range(len(indices)))
ax.set_yticklabels(pretty)
ax.set_xlabel("Feature Importance")
ax.set_title("Top Features in Random Forest Classifier")

fig.tight_layout()
fig.savefig("top_features.pdf", dpi=300, bbox_inches="tight")  # save

def translated_feature_names(columns, mapping):
    """Return a list of display names aligned to `columns`,
    using mapping if present, else the original column name."""
    return [mapping.get(col, col) for col in columns]

feat_names = translated_feature_names(list(design_clean.columns), name_map)

# create permutation importance object using model
# and fit on test set
perm = PermutationImportance(model, random_state=42).fit(X_test, y_test)

# display weights using PermutationImportance object
html = eli5.show_weights(perm, feature_names=feat_names)
with open("permutation_importance.html", "w", encoding="utf-8") as f:
    f.write(html.data)



param_grid = {
    'criterion': ['gini','entropy','log_loss'],
    'n_estimators': [100, 200, 500],
    'max_depth': [5, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 5],
    'bootstrap': [False, True]
}

random_search = RandomizedSearchCV(RandomForestClassifier(),
                                   param_grid, n_jobs=-1, n_iter=50,
                                   random_state=42)
random_search.fit(X_train, y_train)

print("Best Parameters:", random_search.best_params_)
print("Best Estimator:", random_search.best_estimator_)


