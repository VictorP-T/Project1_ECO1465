#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 23 18:28:53 2025

@author: victorpoulin-therrien
"""

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score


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

# Separating Training and Testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train decision tree model
model = DecisionTreeClassifier(criterion="gini")
model.fit(X_train, y_train)

# Plot original tree
plt.figure(figsize=(15, 10))
plot_tree(model, filled=True)
plt.title("Original Decision Tree")
plt.show()

# Model Accuracy before pruning
accuracy_before_pruning = model.score(X_test, y_test)
print("Accuracy before pruning:", accuracy_before_pruning)

# 1) Generate pruning path on TRAIN ONLY
path = model.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = np.unique(path.ccp_alphas)  # dedup

# 2) Cross-validate each alpha on TRAIN
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
means, stds, depths, leaves, models = [], [], [], [], []

for a in ccp_alphas:
    clf = DecisionTreeClassifier(
        criterion="gini",
        ccp_alpha=a,
        random_state=42
    )
    scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    means.append(scores.mean()); stds.append(scores.std())
    clf.fit(X_train, y_train)
    depths.append(clf.get_depth()); leaves.append(clf.get_n_leaves()); models.append(clf)

means, stds = np.array(means), np.array(stds)
depths, leaves = np.array(depths), np.array(leaves)

# 3) 1-SE rule: pick the *smallest* tree whose mean >= (best_mean - best_std)
best_idx = means.argmax()
threshold = means[best_idx] - stds[best_idx]
candidates = np.where(means >= threshold)[0]

# tie-breakers: prefer shallower tree, then fewer leaves, then larger alpha (more pruning)
one_se_idx = candidates[np.lexsort((
    -ccp_alphas[candidates],     # prefer larger alpha (more pruning)
    leaves[candidates],          # fewer leaves
    depths[candidates],          # shallower depth
))][0]

best_pruned_model = models[one_se_idx]

# 4) Final unbiased test score
accuracy_after_pruning = best_pruned_model.score(X_test, y_test)
print(f"Chosen alpha (1-SE): {ccp_alphas[one_se_idx]:.6g}")
print(f"Depth: {best_pruned_model.get_depth()} | Leaves: {best_pruned_model.get_n_leaves()}")
print("Accuracy after pruning (test):", accuracy_after_pruning)

y_pred = best_pruned_model.predict(X_test)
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

classification_report_latex(y_test, y_pred, path="Tree_report.tex")

name_map = {
    "an_bw_s3q5_age_b": "Wife's age",
    "an_ew_pregnancies_before_BL_b": "# pregnancies before baseline",
    "an_agegap_b": "Couple's age gap",
    "TELEPHONIQUE_endline": 'Phone interview at endline'
}

feature_names = [name_map.get(col, col) for col in design_clean.columns]
class_names = ['No birth', 'Any births']

# plot tree
fig, ax = plt.subplots(figsize=(15, 10))
_ = plot_tree(
    best_pruned_model,
    filled=True, rounded=True, impurity=False, fontsize=12,
    feature_names=feature_names,
    class_names=class_names,
    ax=ax
)
ax.set_title("Pruned Decision Tree")
fig.tight_layout()
fig.savefig("decision_tree.pdf", dpi=300, transparent=True, bbox_inches="tight")


