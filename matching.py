

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import statsmodels.api as sm



# -------------------------
Y = "an_ew_any_deliveries_ab_s7q4"

X = [
    "an_bw_polygamous_b",
    "an_bw_modern_cmeth_curr_s11q5_b",
    "bw_s2q19a_radioyn_b",
    "bh_s4q8_childdesired_b",
    "an_bw_s8q1_childdesired_b",
    "an_bw_u5mortality_s9q4_b",
    "an_agegap_b",
    "an_ew_pregnancies_before_BL_b",
    "an_bw_s3q5_age_b",
]

T_treatment = ["arm_free_only", "arm_villf", "arm_vill10", "arm_indivf", "arm_indiv10"]
T_control = "arm_10_only"

C = [
    "prov_BOULKIEMDE", "prov_COMOE", "prov_GANZOURGOU", "prov_GNAGNA",
    "prov_GOURMA", "prov_HOUET", "prov_KOMONDJARI", "prov_KOURITENGA",
    "prov_KOURWEOGO", "prov_MOUHOUN", "prov_NAMENTENGA", "prov_NAYALA",
    "prov_OUBRITENGA", "prov_PASSORE", "prov_SANGUIE", "prov_SANMATENGA",
    "prov_TUY", "prov_YATENGA", "prov_ZONDOMA", "prov_BALE",
    "m_bh_s4q8_childdesired", "m_an_bw_s8q1_childdesired",
    "m_an_bw_u5mortality_s9q4", "m_an_ew_pregnancies_before_BL"
    
]

DATA_PATH = "/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/df_week3_OLS.pkl"


cluster_col = "new_hhid"   

# Matching knobs
CALIPER = 0.05          
LOGIT_C = 1.0         


# -------------------------
# Helper functions
# -------------------------
def smd_unweighted(x_t, x_c):
    mt, mc = np.nanmean(x_t), np.nanmean(x_c)
    vt, vc = np.nanvar(x_t, ddof=1), np.nanvar(x_c, ddof=1)
    sp = np.sqrt((vt + vc) / 2.0)
    return (mt - mc) / sp if (sp is not None and sp > 0) else np.nan

def balance_table(df, treat_col, covars, weight_col=None):
    """Return means and SMDs; if weight_col provided, compute weighted balance."""
    out = []
    t = df[treat_col] == 1
    c = df[treat_col] == 0

    for v in covars:
        xt = df.loc[t, v].astype(float).values
        xc = df.loc[c, v].astype(float).values

        if weight_col is None:
            mt, mc = np.nanmean(xt), np.nanmean(xc)
            s = smd_unweighted(xt, xc)
        else:
            wt = df.loc[t, weight_col].astype(float).values
            wc = df.loc[c, weight_col].astype(float).values
            mt = np.average(xt, weights=wt) if wt.sum() > 0 else np.nan
            mc = np.average(xc, weights=wc) if wc.sum() > 0 else np.nan
            vt = np.average((xt - mt) ** 2, weights=wt) if wt.sum() > 0 else np.nan
            vc = np.average((xc - mc) ** 2, weights=wc) if wc.sum() > 0 else np.nan
            sp = np.sqrt((vt + vc) / 2.0) if (vt == vt and vc == vc) else np.nan
            s = (mt - mc) / sp if (sp == sp and sp > 0) else np.nan

        out.append({"var": v, "mean_treat": mt, "mean_ctrl": mc, "smd": s})

    return pd.DataFrame(out)

def greedy_ps_match_with_replacement(df, ps_col="ps", treat_col="treatment", caliper=0.05):
    """
    1:1 greedy nearest-neighbor matching on propensity score with replacement.
    Returns matched df with weights:
      treated weight = 1
      control weight = number of times used as match
    Drops treated with no control within caliper.
    """
    d = df.copy()
    d["_id"] = np.arange(len(d))

    T = d[d[treat_col] == 1].sort_values(ps_col)
    C = d[d[treat_col] == 0].sort_values(ps_col)

    cps = C[ps_col].values
    cids = C["_id"].values

    pairs = []
    for _, tr in T.iterrows():
        ps_t = tr[ps_col]
        j = int(np.argmin(np.abs(cps - ps_t)))
        if abs(cps[j] - ps_t) <= caliper:
            pairs.append((int(tr["_id"]), int(cids[j])))

    if len(pairs) == 0:
        return None, None

    t_ids = [p[0] for p in pairs]
    c_ids = [p[1] for p in pairs]

    m = d[d["_id"].isin(t_ids + c_ids)].copy()
    m["match_w"] = 0.0
    m.loc[m["_id"].isin(t_ids), "match_w"] = 1.0

    counts = pd.Series(c_ids).value_counts()
    m.loc[m["_id"].isin(counts.index), "match_w"] = (
        m.loc[m["_id"].isin(counts.index), "_id"].map(counts).astype(float)
    )

    info = {
        "n_pairs": len(pairs),
        "n_treated_matched": len(t_ids),
        "n_unique_controls": len(set(c_ids)),
    }
    return m, info

def clustered_effect(df, y_col, treat_col="treatment", weight_col=None, cluster_col="health_center_id"):
    """Regression Y ~ treat with cluster-robust SE; WLS if weight_col is provided."""
    y = df[y_col].astype(float).values
    Xmat = sm.add_constant(df[treat_col].astype(float).values)

    if weight_col is None:
        res = sm.OLS(y, Xmat).fit(cov_type="cluster", cov_kwds={"groups": df[cluster_col].values})
    else:
        w = df[weight_col].astype(float).values
        res = sm.WLS(y, Xmat, weights=w).fit(cov_type="cluster", cov_kwds={"groups": df[cluster_col].values})

    b = res.params[1]
    se = res.bse[1]
    ci = (b - 1.96 * se, b + 1.96 * se)
    return b, se, ci


# -------------------------
# Load + basic cleaning
# -------------------------
df = pd.read_pickle(DATA_PATH)

# keep observed outcome only (as you already do)
df = df[df[Y].notna()].copy()
print(f"Using sample size (observed outcome): {len(df)}")

# sanity: check clustering column exists
if cluster_col not in df.columns:
    raise ValueError(
        f"cluster_col='{cluster_col}' not found in df.columns. "
        "Set cluster_col to your health-center id column name."
    )

# covariate list for matching/PS
covars = X + C

# make sure covariates are numeric and handle missing safely

for v in covars:
    df[v] = pd.to_numeric(df[v], errors="coerce")
# minimal: fill NA in covars with 0 so logit/matching can run

df[covars] = df[covars].fillna(0.0)


# -------------------------
# Run matching for all 5 arms vs control
# -------------------------
pre_smd = pd.DataFrame(index=covars)
post_smd = pd.DataFrame(index=covars)

rows = []      # effect estimates per arm
info_rows = [] # match diagnostics per arm

for arm in T_treatment:
    label = f"{arm} vs {T_control}"
    print("\n" + "=" * 80)
    print(label)
    print("=" * 80)

    d = df[(df[arm] == 1) | (df[T_control] == 1)].copy()
    d["treatment"] = (d[arm] == 1).astype(int)

    n_t = int(d["treatment"].sum())
    n_c = int((d["treatment"] == 0).sum())
    print(f"Raw n: treated={n_t}, control={n_c}, total={len(d)}")

    # --- Unadjusted (benchmark) ---
    b0, se0, ci0 = clustered_effect(d, Y, "treatment", None, cluster_col)

    # --- Propensity score (regularized logit) ---
    ps_model = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("logit", LogisticRegression(max_iter=2000, C=LOGIT_C, solver="lbfgs"))
    ])
    Z = d[covars].astype(float).values
    t = d["treatment"].values
    ps_model.fit(Z, t)
    d["ps"] = ps_model.predict_proba(Z)[:, 1]

    # --- Balance PRE ---
    bt_pre = balance_table(d, "treatment", covars)
    pre_smd[arm] = bt_pre.set_index("var")["smd"]

    # --- Match ---
    m, info = greedy_ps_match_with_replacement(d, ps_col="ps", treat_col="treatment", caliper=CALIPER)

    if m is None:
        print(f"No matches within caliper={CALIPER}. Try a larger caliper (e.g., 0.10).")
        info_rows.append({
            "arm": arm, "status": "NO_MATCH",
            "raw_n_treat": n_t, "raw_n_ctrl": n_c,
            "n_pairs": 0, "n_treated_matched": 0, "n_unique_controls": 0
        })
        rows.append({
            "arm": arm,
            "unadj_b": b0, "unadj_se": se0, "unadj_ci_low": ci0[0], "unadj_ci_high": ci0[1],
            "matched_b": np.nan, "matched_se": np.nan, "matched_ci_low": np.nan, "matched_ci_high": np.nan
        })
        post_smd[arm] = np.nan
        continue

    print(f"Matched: pairs={info['n_pairs']}, treated matched={info['n_treated_matched']}, unique controls used={info['n_unique_controls']}")

    # --- Balance POST (weighted) ---
    bt_post = balance_table(m, "treatment", covars, weight_col="match_w")
    post_smd[arm] = bt_post.set_index("var")["smd"]

    # --- Matched ITT with cluster SE (WLS using match weights) ---
    bm, sem, cim = clustered_effect(m, Y, "treatment", weight_col="match_w", cluster_col=cluster_col)

    rows.append({
        "arm": arm,
        "raw_n_treat": n_t, "raw_n_ctrl": n_c,
        "matched_pairs": info["n_pairs"],
        "matched_treat": info["n_treated_matched"],
        "matched_unique_ctrl": info["n_unique_controls"],
        "unadj_b": b0, "unadj_se": se0, "unadj_ci_low": ci0[0], "unadj_ci_high": ci0[1],
        "matched_b": bm, "matched_se": sem, "matched_ci_low": cim[0], "matched_ci_high": cim[1],
        "pre_max_abs_smd": float(bt_pre["smd"].abs().max()),
        "post_max_abs_smd": float(bt_post["smd"].abs().max()),
        "pre_share_abs_smd_lt_0p1": float((bt_pre["smd"].abs() < 0.1).mean()),
        "post_share_abs_smd_lt_0p1": float((bt_post["smd"].abs() < 0.1).mean()),
    })

    info_rows.append({
        "arm": arm, "status": "OK",
        "raw_n_treat": n_t, "raw_n_ctrl": n_c,
        **info
    })

# -------------------------
# Build combined tables
# -------------------------
combined_smd = pd.concat({"PRE_SMD": pre_smd, "POST_SMD": post_smd}, axis=1)

summary = pd.DataFrame({
    "PRE_max|SMD|": pre_smd.abs().max(axis=0),
    "POST_max|SMD|": post_smd.abs().max(axis=0),
    "PRE_%(|SMD|<0.1)": (pre_smd.abs() < 0.1).mean(axis=0),
    "POST_%(|SMD|<0.1)": (post_smd.abs() < 0.1).mean(axis=0),
}).sort_index()

results = pd.DataFrame(rows)
match_info = pd.DataFrame(info_rows)

# -------------------------
# Print compact views
# -------------------------
print("\n" + "=" * 80)
print("BALANCE SUMMARY BY ARM")
print("=" * 80)
print(summary)

print("\n" + "=" * 80)
print("MATCHING EFFECT ESTIMATES (unadjusted vs matched; cluster SE at health center)")
print("=" * 80)
cols_show = [
    "arm",
    "raw_n_treat", "raw_n_ctrl",
    "matched_pairs", "matched_treat", "matched_unique_ctrl",
    "unadj_b", "unadj_se", "unadj_ci_low", "unadj_ci_high",
    "matched_b", "matched_se", "matched_ci_low", "matched_ci_high",
    "pre_max_abs_smd", "post_max_abs_smd",
]
print(results[cols_show].round(4))

print("\n" + "=" * 80)
print("TOP 10 MOST IMBALANCED COVARIATES (PRE) for each arm (by |SMD|)")
print("=" * 80)
for arm in T_treatment:
    tmp = pre_smd[arm].abs().sort_values(ascending=False).head(10)
    print(f"\n{arm} (top 10 |SMD| PRE):")
    print(tmp)

print("\n" + "=" * 80)
print("TOP 10 MOST IMBALANCED COVARIATES (POST) for each arm (by |SMD|)")
print("=" * 80)
for arm in T_treatment:
    tmp = post_smd[arm].abs().sort_values(ascending=False).head(10)
    print(f"\n{arm} (top 10 |SMD| POST):")
    print(tmp)

# -------------------------
# Save for write-up
# -------------------------
combined_smd.to_csv("balance_combined_pre_post_smd.csv")
summary.to_csv("balance_summary_by_arm.csv")
results.to_csv("matching_effects_by_arm.csv", index=False)
match_info.to_csv("matching_matchinfo_by_arm.csv", index=False)

print("\nSaved:")
print("- balance_combined_pre_post_smd.csv")
print("- balance_summary_by_arm.csv")
print("- matching_effects_by_arm.csv")
print("- matching_matchinfo_by_arm.csv")


# ---------- helpers ----------
def balance_table_smd(df, treat_col, covars, weight_col=None):
    """
    Returns a df with SMD for each covariate.
    If weight_col is provided, uses weighted means/variances.
    """
    t = df[treat_col] == 1
    c = df[treat_col] == 0
    out = []

    for v in covars:
        xt = df.loc[t, v].astype(float).values
        xc = df.loc[c, v].astype(float).values

        if weight_col is None:
            mt, mc = np.mean(xt), np.mean(xc)
            vt, vc = np.var(xt, ddof=1), np.var(xc, ddof=1)
        else:
            wt = df.loc[t, weight_col].astype(float).values
            wc = df.loc[c, weight_col].astype(float).values
            mt = np.average(xt, weights=wt)
            mc = np.average(xc, weights=wc)
            vt = np.average((xt - mt) ** 2, weights=wt)
            vc = np.average((xc - mc) ** 2, weights=wc)

        sp = np.sqrt((vt + vc) / 2.0)
        smd = (mt - mc) / sp if sp > 0 else np.nan
        out.append({"var": v, "smd": smd})

    return pd.DataFrame(out).set_index("var")

def summarize_weights(w):
    w = np.asarray(w, float)
    return {
        "mean": np.mean(w),
        "sd": np.std(w),
        "min": np.min(w),
        "p50": np.quantile(w, 0.50),
        "p90": np.quantile(w, 0.90),
        "p95": np.quantile(w, 0.95),
        "p99": np.quantile(w, 0.99),
        "max": np.max(w),
    }

# ---------- user inputs (use yours) ----------
y_col = Y[0]
arms = T_treatment
control_arm = T_control

# covariates used to FIT the propensity model
cov_ps = X + C 

# covariates to DISPLAY in the balance tables 
cov_show = X

EPS = 1e-3   # to avoid infinite weights; clips ps into [EPS, 1-EPS]
LOGIT_C = 1.0

# Make sure covariates are numeric + fill NA 
for v in set(cov_ps + cov_show):
    df[v] = pd.to_numeric(df[v], errors="coerce")
df[cov_ps] = df[cov_ps].fillna(0.0)
df[cov_show] = df[cov_show].fillna(0.0)

# ---------- storage ----------
pre_smd = pd.DataFrame(index=cov_show)
post_smd = pd.DataFrame(index=cov_show)
wdiag_rows = []

# ---------- loop arms ----------
for arm in arms:
    d = df[(df[arm] == 1) | (df[control_arm] == 1)].copy()
    d["treatment"] = (d[arm] == 1).astype(int)

    Z = d[cov_ps].astype(float).values
    t = d["treatment"].values

    ps_model = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("logit", LogisticRegression(max_iter=2000, C=LOGIT_C, solver="lbfgs"))
    ])
    ps_model.fit(Z, t)
    ps = ps_model.predict_proba(Z)[:, 1]
    ps = np.clip(ps, EPS, 1 - EPS)
    d["ps"] = ps

    # stabilized ATE weights
    pi = d["treatment"].mean()
    d["ipw_w"] = np.where(d["treatment"] == 1, pi / d["ps"], (1 - pi) / (1 - d["ps"]))

    # Balance: PRE and POST
    pre_smd[arm]  = balance_table_smd(d, "treatment", cov_show)["smd"]
    post_smd[arm] = balance_table_smd(d, "treatment", cov_show, weight_col="ipw_w")["smd"]

    # Weight diagnostics (overall + by group)
    w_all = d["ipw_w"].values
    w_t = d.loc[d["treatment"] == 1, "ipw_w"].values
    w_c = d.loc[d["treatment"] == 0, "ipw_w"].values

    wdiag_rows.append({
        "arm": f"{arm} vs {control_arm}",
        "n_treat": int(d["treatment"].sum()),
        "n_ctrl": int((d["treatment"] == 0).sum()),
        **{f"all_{k}": v for k, v in summarize_weights(w_all).items()},
        **{f"treat_{k}": v for k, v in summarize_weights(w_t).items()},
        **{f"ctrl_{k}": v for k, v in summarize_weights(w_c).items()},
    })

# ---------- outputs ----------
# 1) Combined balance tables (SMDs)
pre_smd_rounded = pre_smd.round(3)
post_smd_rounded = post_smd.round(3)

print("\n=== IPW Balance PRE (SMDs) ===")
print(pre_smd_rounded)

print("\n=== IPW Balance POST (SMDs) ===")
print(post_smd_rounded)

# 2) Balance summaries (nice 1-liners per arm)
summary = pd.DataFrame({
    "PRE_max|SMD|": pre_smd.abs().max(axis=0),
    "POST_max|SMD|": post_smd.abs().max(axis=0),
    "PRE_%(|SMD|<0.1)": (pre_smd.abs() < 0.1).mean(axis=0),
    "POST_%(|SMD|<0.1)": (post_smd.abs() < 0.1).mean(axis=0),
}).round(3)

print("\n=== Balance summary by arm ===")
print(summary)

# 3) Weight diagnostics table
wdiag = pd.DataFrame(wdiag_rows)
print("\n=== IPW weight diagnostics (key columns) ===")
print(wdiag[["arm", "n_treat", "n_ctrl", "all_p99", "all_max", "ctrl_p99", "ctrl_max", "treat_p99", "treat_max"]].round(3))

# Optional: save to CSV
pre_smd_rounded.to_csv("ipw_balance_pre_smd_cov9.csv")
post_smd_rounded.to_csv("ipw_balance_post_smd_cov9.csv")


