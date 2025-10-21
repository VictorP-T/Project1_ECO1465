import pandas as pd
import numpy as np

def create_summary_statistics_table(df, output_csv=None):
    """
    Create summary statistics table similar to Stata's estpost sum
    Handles Yes/No variables and categorical data
    
    Args:
        df: DataFrame with the data
        output_csv: Optional path to save CSV file
    
    Returns:
        DataFrame with summary statistics
    """
    
    # Define variable groups
    demog_vars = [
        'an_bw_s3q5_age',  # Woman's age
        'an_bw_husb_age',  # Husband's age
        'an_bw_polygamous',  # Polygamous household
        'an_bw_muslim_s3q8',  # muslim
        'bw_noformal_school',  # no formal education
        'bw_s2q18_elecyn',  # access to electricity
        'bw_s2q19a_radioyn', # access to radio
        'an_bw_has_toilet', # has a toilet
        'an_bw_s2q24_cement_floor', # cement flooring
    ]
    
    fert_vars = [
        'an_ew_pregnancies_before_BL',  # Pregnancies before baseline
        'bw_want_newchild_s12q1', # wants another child
        'an_bw_nextchild_less2y_s12q3',  # Wants child in next 2 years
        'an_bw_s8q1_childdesired',  # Desired number of children
    ]
    
    contra_vars = [
        'an_bw_contra_heard_s11q1',  # Heard of contraception
        'an_bw_modern_cmeth_ever_s11q3', # ever used modern contra
        'an_bw_modern_cmeth_curr_s11q5',  # Currently using modern contraception
        'an_bw_curr_users_implant', # % users using implants
        'an_bw_curr_users_inject', # % users using injectables
        'dist_finalvill_csps1', # distance to health center
        'an_unmet', # unmet needs
        'an_able_contra',
    ]
    
    # Combine all variables
    all_vars = demog_vars + fert_vars + contra_vars
    
    # Check which variables exist
    available_vars = [var for var in all_vars if var in df.columns]
    missing_vars = [var for var in all_vars if var not in df.columns]
    
    if missing_vars:
        print(f"\nVariables not found in dataset:")
        for var in missing_vars:
            print(f"  - {var}")
    
    # Calculate summary statistics
    summary_stats = []
    
    for var in available_vars:
        try:
            # Get the data
            data = df[var].copy()
            
            # Handle different data types
            if data.dtype == 'object' or data.dtype.name == 'category':
                # Check if it's Yes/No variable
                unique_vals = data.dropna().unique()
                if len(unique_vals) <= 10:  # Show unique values for small sets
                    print(f"\n{var} has values: {unique_vals}")
                
                # Convert Yes/No to 1/0
                if data.dtype.name == 'category' and set(data.cat.categories).issubset({'Yes', 'No', 'yes', 'no'}):
                    print(f"  Converting Yes/No to 1/0 for {var}")
                    # Convert categorical to string first, then map
                    numeric_data = data.astype(str).map({'Yes': 1, 'yes': 1, 'No': 0, 'no': 0})
                    numeric_data = pd.to_numeric(numeric_data, errors='coerce')
                elif set(str(v).lower() for v in data.dropna().unique()).issubset({'yes', 'no'}):
                    print(f"  Converting Yes/No to 1/0 for {var}")
                    numeric_data = data.astype(str).map({'Yes': 1, 'yes': 1, 'No': 0, 'no': 0})
                    numeric_data = pd.to_numeric(numeric_data, errors='coerce')
                # Try to convert categorical to numeric
                elif data.dtype.name == 'category':
                    numeric_data = pd.to_numeric(data, errors='coerce')
                else:
                    # Try to convert to numeric, will become NaN if not possible
                    numeric_data = pd.to_numeric(data, errors='coerce')
            else:
                numeric_data = data
            
            # Calculate statistics
            if numeric_data.notna().sum() > 0:
                mean = numeric_data.mean()
                std = numeric_data.std()
                count = numeric_data.notna().sum()
            else:
                mean = np.nan
                std = np.nan
                count = 0
            
            summary_stats.append({
                'Variable': var,
                'Mean': mean,
                'SD': std,
                'N': count
            })
            
        except Exception as e:
            print(f"  Error processing {var}: {e}")
            summary_stats.append({
                'Variable': var,
                'Mean': np.nan,
                'SD': np.nan,
                'N': 0
            })
    
    # Create DataFrame
    summary_df = pd.DataFrame(summary_stats)
    
    # Format the output
    summary_df['Mean'] = summary_df['Mean'].round(3)
    summary_df['SD'] = summary_df['SD'].round(3)
    summary_df['N'] = summary_df['N'].fillna(0).astype(int)
    
    # Add variable labels
    variable_labels = {
        'an_bw_s3q5_age': "Wife's age",
        'an_bw_husb_age': "Husband's age",
        'an_bw_polygamous': 'Wife reports husband is polygamous',
        'an_bw_muslim_s3q8': 'Muslim',
        'bw_noformal_school': 'Wife has no formal education',
        'bw_s2q18_elecyn': 'HH has access to electricity network',
        'bw_s2q19a_radioyn': 'HH has a radio',
        'an_bw_has_toilet': 'HH has a toilet',
        'an_bw_s2q24_cement_floor': 'HH has a cement/tiled floor',
        'an_ew_pregnancies_before_BL': 'Number of pregnancies before baseline',
        'bw_want_newchild_s12q1': 'Wants another child',
        'an_bw_nextchild_less2y_s12q3': 'Wants another child in next 2 years',
        'an_bw_s8q1_childdesired': 'Total number of children desired',
        'an_bw_contra_heard_s11q1': 'Ever heard of contraception',
        'an_bw_modern_cmeth_ever_s11q3': 'Ever used modern contraception',
        'an_bw_modern_cmeth_curr_s11q5': 'Currently using modern contraception',
        'an_bw_curr_users_implant': 'Share of implant users among current users',
        'an_bw_curr_users_inject': 'Share of injectable users among current users',
        'dist_finalvill_csps1': 'Distance (km) to health center',
        'an_unmet': 'Has unmet need for contraception',
        'an_able_contra': 'Could not afford contraception if wanted'
    }
    
    summary_df['Label'] = summary_df['Variable'].map(variable_labels).fillna(summary_df['Variable'])
    
    # Add section labels
    section_map = {}
    for var in demog_vars:
        section_map[var] = 'Demographics'
    for var in fert_vars:
        section_map[var] = 'Fertility'
    for var in contra_vars:
        section_map[var] = 'Contraception'
    
    summary_df['Section'] = summary_df['Variable'].map(section_map)
    
    # Remove rows with no data
    summary_df_clean = summary_df[summary_df['N'] > 0].copy()
    
    # Reorder columns
    summary_df_clean = summary_df_clean[['Section', 'Variable', 'Label', 'Mean', 'SD', 'N']]
    
    # Sort by section order
    section_order = ['Demographics', 'Fertility', 'Contraception']
    summary_df_clean['Section_order'] = summary_df_clean['Section'].map({s: i for i, s in enumerate(section_order)})
    summary_df_clean = summary_df_clean.sort_values('Section_order').drop('Section_order', axis=1)
    
    # Print the table nicely
    print("\n" + "="*80)
    print("SUMMARY STATISTICS TABLE")
    print("="*80)
    
    for section in section_order:
        section_data = summary_df_clean[summary_df_clean['Section'] == section]
        if not section_data.empty:
            print(f"\n{section}:")
            print("-" * 80)
            print(section_data[['Label', 'Mean', 'SD', 'N']].to_string(index=False))
    
    print("\n" + "="*80)
    
    # Save to CSV if path provided
    if output_csv:
        summary_df_clean.to_csv(output_csv, index=False)
        print(f"\nCSV file saved to: {output_csv}")
    
    return summary_df_clean

# Main script
if __name__ == "__main__":
    # Load data
    data_path = "/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/final_analysis_dataset.pkl"
    
    print("Loading data...")
    df = pd.read_pickle(data_path)
    print(f"Data loaded: {len(df):,} observations")
    
    # Create summary statistics table
    summary_stats = create_summary_statistics_table(
        df, 
        output_csv="/Users/victorpoulin-therrien/Documents/MA_UofT/Causal_ML/Paper/Data/Analysis/Table1_summstats.csv"
    )
    
    print("\nSummary statistics saved to Table1_summstats.csv")
    print("You can open this file in Excel or any spreadsheet program.")