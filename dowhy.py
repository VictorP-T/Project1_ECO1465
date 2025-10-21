import dowhy
from dowhy import CausalModel
import pandas as pd
import networkx as nx
import numpy as np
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

# Control arm
T_control = "arm_10_only"

C = [
    "prov_BOULKIEMDE", "prov_COMOE", "prov_GANZOURGOU", "prov_GNAGNA",
    "prov_GOURMA", "prov_HOUET", "prov_KOMONDJARI", "prov_KOURITENGA",
    "prov_KOURWEOGO", "prov_MOUHOUN", "prov_NAMENTENGA", "prov_NAYALA",
    "prov_OUBRITENGA", "prov_PASSORE", "prov_SANGUIE", "prov_SANMATENGA",
    "prov_TUY", "prov_YATENGA", "prov_ZONDOMA", "prov_BALE"
]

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

# Store results
results = {}

# Loop over each treatment arm
for treatment_arm in T_treatment:
    print(f"\n{'='*60}")
    print(f"Comparing: {treatment_arm} vs {T_control}")
    print('='*60)
    
    # Create subset with only treatment arm and control
    df_subset = df[(df[treatment_arm] == 1) | (df[T_control] == 1)].copy()
    
    # Create binary treatment variable (1 = treatment, 0 = control)
    df_subset['treatment'] = df_subset[treatment_arm].astype(int)
    
    print(f"Sample size: {len(df_subset)}")
    print(f"Treatment group: {df_subset['treatment'].sum()}")
    print(f"Control group: {(df_subset['treatment'] == 0).sum()}")
    
    # Create the CausalModel
    model = CausalModel(
        data=df_subset,
        treatment='treatment',
        outcome=Y[0],
        common_causes=C + X,
        graph=causal_graph
    )
    
    # Identify the causal effect
    identified_estimand = model.identify_effect(
        proceed_when_unidentifiable=True
    )
    print(identified_estimand)
    
    # Estimate the causal effect
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression",
        control_value=0,
        treatment_value=1
    )
    
    print(f"\nEffect: {estimate.value:.6f}")
    
    # Get p-value
    p_val = estimate.test_stat_significance()['p_value']
    if isinstance(p_val, (list, np.ndarray)):
        p_val = float(p_val[0])
    print(f"P-value: {p_val:.6f}")
    
    # Placebo refutation
    res_placebo = model.refute_estimate(
        identified_estimand, 
        estimate,
        method_name="placebo_treatment_refuter",
        placebo_type="permute",
        num_simulations=50
    )
    print(f"Placebo effect (should be ~0): {res_placebo.new_effect:.6f}")
    
    # Store results
    results[treatment_arm] = {
        'effect': estimate.value,
        'p_value': p_val,
        'placebo': res_placebo.new_effect
    }

# Print summary table
print(f"\n\n{'='*60}")
print("SUMMARY OF RESULTS")
print('='*60)
print(f"{'Treatment Arm':<20} {'Effect':>10} {'P-value':>10} {'Placebo':>10}")
print('-'*50)
for arm, res in results.items():
    print(f"{arm:<20} {res['effect']:>10.4f} {res['p_value']:>10.4f} {res['placebo']:>10.4f}")