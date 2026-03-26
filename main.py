"""
Main executable script for the Preprocessing Essentials project.
Demonstrates feature encoding, scaling, and distance metric analysis.

Run with: python main.py
"""

import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler

from data_sample import load_sample_data, get_feature_descriptions, get_preprocessing_config
from preprocessing_pipeline import (
    create_preprocessor, 
    get_distance_metrics, 
    create_comparison_dataframe
)


def print_header(title):
    """Print a formatted section header."""
    print(f"\n{'='*80}")
    print(f"{title:^80}")
    print(f"{'='*80}\n")


def step_1_load_data():
    """Step 1: Load and display the raw data."""
    print_header("Step 1: Load Sample Data")
    
    data = load_sample_data()
    print("Raw DataFrame:")
    print(data)
    print(f"\nShape: {data.shape}")
    print(f"Data types:\n{data.dtypes}\n")
    
    # Display feature descriptions
    print("Feature Descriptions:")
    for feature, desc in get_feature_descriptions().items():
        print(f"  • {feature}: {desc}")
    
    return data


def step_2_preprocessing_plan(data):
    """Step 2: Show the preprocessing plan."""
    print_header("Step 2: Preprocessing Plan")
    
    config = get_preprocessing_config()
    
    print("ENCODING STRATEGY:")
    print(f"  One-Hot Encode (Nominal - no inherent order):")
    for feat in config['nominal_features']:
        print(f"    • {feat}")
    
    print(f"\n  Ordinal Encode (Ordinal - preserves ranking):")
    for feat, categories in config['ordinal_features'].items():
        print(f"    • {feat}: {' < '.join(categories)}")
    
    print(f"\nSCALING STRATEGY:")
    print(f"  Robust Scaling (resistant to outliers):")
    for feat in config['numeric_features']['robust']:
        print(f"    • {feat}")
    
    print(f"\n  Standardization (Z-score normalization):")
    for feat in config['numeric_features']['standard']:
        print(f"    • {feat}")


def step_3_apply_transformation(data):
    """Step 3: Apply ColumnTransformer."""
    print_header("Step 3: Apply ColumnTransformer")
    
    preprocessor = create_preprocessor()
    transformed = preprocessor.fit_transform(data)
    
    print(f"Transformation successful!")
    print(f"  Input shape: {data.shape}")
    print(f"  Output shape: {transformed.shape}")
    
    print(f"\nFirst 3 rows (transformed):")
    print(transformed[:3])
    
    # Get feature names
    feature_names = preprocessor.get_feature_names_out()
    print(f"\nOutput Feature Names:")
    for i, name in enumerate(feature_names, 1):
        print(f"  {i}. {name}")
    
    return transformed, preprocessor


def step_4_distance_analysis(data):
    """Step 4: Analyze distances before/after scaling."""
    print_header("Step 4: Distance Analysis - Before vs After Scaling")
    
    # Extract numeric columns for analysis
    data_numeric = data[['Income', 'Hours_Worked']]
    
    print("Analyzing features: Income, Hours_Worked")
    print("Data (first 3 rows):")
    print(data_numeric.iloc[:3].values)
    
    # Before scaling
    print("\n" + "-"*80)
    print("BEFORE SCALING:")
    print("-"*80)
    metrics_before = get_distance_metrics(data_numeric.values, 'none')
    print(f"  Euclidean distances: {[f'{x:.2f}' for x in metrics_before['euclidean']]}")
    print(f"  Manhattan distances: {[f'{x:.0f}' for x in metrics_before['manhattan']]}")
    print("\n  ⚠ Issue: Income (25k-52k range) dominates Hours_Worked (35-50 range)")
    print("           High-variance feature drowns out low-variance feature")
    
    # After standardization
    print("\n" + "-"*80)
    print("AFTER STANDARDIZATION (Z-score):")
    print("-"*80)
    metrics_std = get_distance_metrics(data_numeric.values, 'standard')
    print(f"  Euclidean distances: {[f'{x:.4f}' for x in metrics_std['euclidean']]}")
    print(f"  Manhattan distances: {[f'{x:.4f}' for x in metrics_std['manhattan']]}")
    print("\n  ✓ Both features now equally weighted")
    print("    Relative distances shifted and more balanced")
    
    # After robust scaling
    print("\n" + "-"*80)
    print("AFTER ROBUST SCALING (resistant to outliers):")
    print("-"*80)
    metrics_robust = get_distance_metrics(data_numeric.values, 'robust')
    print(f"  Euclidean distances: {[f'{x:.4f}' for x in metrics_robust['euclidean']]}")
    print(f"  Manhattan distances: {[f'{x:.4f}' for x in metrics_robust['manhattan']]}")
    print("\n  ✓ Outlier-resistant scaling preserves data distribution")
    
    return metrics_before, metrics_std, metrics_robust


def step_5_create_comparison_table(data):
    """Step 5: Create comprehensive comparison table."""
    print_header("Step 5: Comprehensive Distance Comparison")
    
    data_numeric = data[['Income', 'Hours_Worked']]
    euc_comp, man_comp = create_comparison_dataframe(data_numeric)
    
    print("EUCLIDEAN DISTANCES:")
    print(euc_comp.to_string(index=False))
    
    print("\n\nMANHATTAN DISTANCES:")
    print(man_comp.to_string(index=False))


def step_6_key_findings():
    """Step 6: Summarize key findings."""
    print_header("Step 6: Key Findings & Insights")
    
    findings = """
1. FEATURE SCALING MATTERS
   • Before scaling: Income differences (thousands) overshadow Hours differences (units)
   • After scaling: Both features contribute equally to distance calculations
   • Impact: Different k-NN neighbors, cluster assignments, and model predictions
   
2. OUTLIER HANDLING
   • Dataset has extreme outlier: 300,000 BDT income vs normal range 25k-52k
   • Robust Scaling (median + IQR): Best for outlier-resistant preprocessing
   • Standardization: Would be stretched by extreme values
   • Min-Max: Would compress normal values to reserve space for outlier
   
3. ENCODING STRATEGY
   • Nominal features (Department, Location): One-Hot Encoding prevents spurious ordering
   • Ordinal features (Education, Performance): Ordinal Encoding preserves natural ranking
   • Mixing encodings: Critical for accurate model interpretation and performance
   
4. PRACTICAL IMPLICATIONS
   ✓ Distance-based algorithms (k-NN, k-Means) REQUIRE proper scaling
   ✓ Feature scaling improves model fairness (no single feature dominates)
   ✓ Proper preprocessing is 50% of ML success
   ✓ ColumnTransformer enables unified, production-ready pipelines
   
5. WHEN TO USE EACH SCALER
   ┌─────────────────────┬──────────────────────┬─────────────────────────────┐
   │ Algorithm/Scenario  │ Recommended Scaler   │ Reason                      │
   ├─────────────────────┼──────────────────────┼─────────────────────────────┤
   │ k-NN, k-Means       │ StandardScaler       │ Euclidean distance          │
   │ Data with outliers  │ RobustScaler         │ Median + IQR resistant      │
   │ Bounded data (0,1)  │ MinMaxScaler         │ Preserves natural bounds    │
   │ Tree-based models   │ None needed          │ Trees are scale-invariant   │
   └─────────────────────┴──────────────────────┴─────────────────────────────┘
    """
    print(findings)


def main():
    """Execute the complete preprocessing pipeline demonstration."""
    
    print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                   PREPROCESSING ESSENTIALS PROJECT                         ║
║           Feature Encoding, Scaling & Distance Metrics Analysis           ║
╚════════════════════════════════════════════════════════════════════════════╝
    """)
    
    try:
        # Execute all steps
        data = step_1_load_data()
        step_2_preprocessing_plan(data)
        transformed, preprocessor = step_3_apply_transformation(data)
        metrics_before, metrics_std, metrics_robust = step_4_distance_analysis(data)
        step_5_create_comparison_table(data)
        step_6_key_findings()
        
        print_header("Execution Complete ✓")
        print("All preprocessing steps executed successfully!")
        print("\nNext Steps:")
        print("  1. Review the results above")
        print("  2. Check preprocessing_pipeline.py for reusable functions")
        print("  3. Use ColumnTransformer in your own ML projects")
        print("  4. Experiment with different scalers and distance metrics")
        
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
