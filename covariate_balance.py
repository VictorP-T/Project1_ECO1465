#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct 20 19:03:56 2025

@author: victorpoulin-therrien
"""

import pandas as pd
import numpy as np

# Load your data
df = pd.read_pickle("/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/final_analysis_dataset.pkl")

# Define covariates and treatment arms
covariates = [
    'an_bw_s3q5_age',
    'an_bw_husb_age',
    'an_bw_s8q1_childdesired',
    'an_ew_pregnancies_before_BL',
    'an_bw_contra_heard_s11q1',
    'an_bw_modern_cmeth_curr_s11q5'
]

arms = [
    'arm_free_only',
    'arm_10_only',
    'arm_villf',
    'arm_vill10',
    'arm_indivf',
    'arm_indiv10'
]

# Create summary statistics table
results = []

for arm in arms:
    # Filter data for this arm
    arm_data = df[df[arm] == 1]
    
    for covariate in covariates:
        # Calculate statistics
        mean = arm_data[covariate].mean()
        std = arm_data[covariate].std()
        n = arm_data[covariate].count()
        
        results.append({
            'Treatment Arm': arm,
            'Covariate': covariate,
            'Mean': round(mean, 2),
            'Std Dev': round(std, 2),
            'N': n
        })

# Create DataFrame with results
summary_table = pd.DataFrame(results)

# Display the table
print(summary_table)

# Optional: Pivot table for easier viewing
pivot_summary = summary_table.pivot(index='Covariate', columns='Treatment Arm', values=['Mean', 'Std Dev', 'N'])
print("\n\nPivot Table View:")
print(pivot_summary)