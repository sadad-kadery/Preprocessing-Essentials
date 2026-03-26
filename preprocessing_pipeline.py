"""
Reusable preprocessing pipeline module.
Provides ColumnTransformer setup for encoding and scaling mixed-type features.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder, OrdinalEncoder, 
    StandardScaler, RobustScaler, MinMaxScaler
)


def create_preprocessor():
    """
    Create and return a configured ColumnTransformer.
    
    Transformations:
    ----------------
    1. One-Hot Encode: Department, Location (nominal - no inherent order)
    2. Ordinal Encode: Experience_Level (Junior=0, Mid=1, Senior=2)
    3. Ordinal Encode: Performance_Rating (Low=0, Average=1, Good=2, Excellent=3)
    4. Robust Scale: Income, Hours_Worked (resistant to outliers)
    5. Standard Scale: Satisfaction_Score (Z-score normalization)
    
    Returns:
    --------
    sklearn.compose.ColumnTransformer
        Fitted transformer ready for use
    
    Example:
    --------
    >>> from preprocessing_pipeline import create_preprocessor
    >>> from data_sample import load_sample_data
    >>> 
    >>> data = load_sample_data()
    >>> preprocessor = create_preprocessor()
    >>> transformed = preprocessor.fit_transform(data)
    >>> feature_names = preprocessor.get_feature_names_out()
    """
    
    # Define ordinal category orderings
    exp_categories = [['Junior', 'Mid', 'Senior']]
    perf_categories = [['Low', 'Average', 'Good', 'Excellent']]
    
    # Create the ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            # Nominal variables: One-Hot Encoding
            # sparse_output=False returns dense array
            # drop='first' removes first category to avoid multicollinearity
            ('onehot', 
             OneHotEncoder(sparse_output=False, drop='first'), 
             ['Department', 'Location']),
            
            # Ordinal variable: Experience Level
            ('ordinal_exp', 
             OrdinalEncoder(categories=exp_categories), 
             ['Experience_Level']),
            
            # Ordinal variable: Performance Rating
            ('ordinal_perf', 
             OrdinalEncoder(categories=perf_categories), 
             ['Performance_Rating']),
            
            # Numeric variables: Robust Scaling (resistant to outliers)
            ('robust', 
             RobustScaler(), 
             ['Income', 'Hours_Worked']),
            
            # Numeric variable: Standardization (Z-score)
            ('standard', 
             StandardScaler(), 
             ['Satisfaction_Score'])
        ]
    )
    
    return preprocessor


def get_distance_metrics(data, scaler_type='none'):
    """
    Calculate Euclidean and Manhattan distances for first 3 data points.
    
    Parameters:
    -----------
    data : np.ndarray or pd.DataFrame
        Data to analyze (should have at least numeric columns)
    scaler_type : str, default='none'
        Type of scaling: 'none', 'standard', 'robust', 'minmax'
    
    Returns:
    --------
    dict
        Dictionary with Euclidean and Manhattan distances for all pairs
    
    Example:
    --------
    >>> from data_sample import load_sample_data
    >>> data = load_sample_data()[['Income', 'Hours_Worked']]
    >>> metrics_before = get_distance_metrics(data.values, 'none')
    >>> print(f"Euclidean P1-P2: {metrics_before['euclidean'][0]:.2f}")
    """
    
    # Extract first 3 rows and select numeric columns
    if isinstance(data, pd.DataFrame):
        subset = data.iloc[:3].values
    else:
        subset = data[:3]
    
    # Apply scaling if specified
    if scaler_type == 'standard':
        scaler = StandardScaler()
        subset = scaler.fit_transform(subset)
    elif scaler_type == 'robust':
        scaler = RobustScaler()
        subset = scaler.fit_transform(subset)
    elif scaler_type == 'minmax':
        scaler = MinMaxScaler()
        subset = scaler.fit_transform(subset)
    # 'none': no scaling applied
    
    # Extract points
    p1, p2, p3 = subset[0], subset[1], subset[2]
    
    # Calculate distances
    def euclidean_distance(p1, p2):
        return np.linalg.norm(p1 - p2)
    
    def manhattan_distance(p1, p2):
        return np.sum(np.abs(p1 - p2))
    
    return {
        'euclidean': [
            euclidean_distance(p1, p2),
            euclidean_distance(p1, p3),
            euclidean_distance(p2, p3)
        ],
        'manhattan': [
            manhattan_distance(p1, p2),
            manhattan_distance(p1, p3),
            manhattan_distance(p2, p3)
        ],
        'pairs': ['P1-P2', 'P1-P3', 'P2-P3']
    }


def create_comparison_dataframe(data_numeric_cols):
    """
    Create a comprehensive comparison of distance metrics across scalers.
    
    Parameters:
    -----------
    data_numeric_cols : pd.DataFrame or np.ndarray
        Numeric features to analyze
    
    Returns:
    --------
    pd.DataFrame
        Comparison table with distances for none/standard/robust scaling
    
    Example:
    --------
    >>> from data_sample import load_sample_data
    >>> from preprocessing_pipeline import create_comparison_dataframe
    >>> data = load_sample_data()[['Income', 'Hours_Worked']]
    >>> comparison = create_comparison_dataframe(data)
    >>> print(comparison)
    """
    
    # Get metrics for each scaler type
    metrics_none = get_distance_metrics(data_numeric_cols, 'none')
    metrics_std = get_distance_metrics(data_numeric_cols, 'standard')
    metrics_robust = get_distance_metrics(data_numeric_cols, 'robust')
    
    # Create Euclidean comparison
    euc_comparison = pd.DataFrame({
        'Pair': metrics_none['pairs'],
        'Before Scaling': [f'{x:.2f}' for x in metrics_none['euclidean']],
        'After Standardization': [f'{x:.4f}' for x in metrics_std['euclidean']],
        'After Robust': [f'{x:.4f}' for x in metrics_robust['euclidean']]
    })
    
    # Create Manhattan comparison
    man_comparison = pd.DataFrame({
        'Pair': metrics_none['pairs'],
        'Before Scaling': [f'{x:.2f}' for x in metrics_none['manhattan']],
        'After Standardization': [f'{x:.4f}' for x in metrics_std['manhattan']],
        'After Robust': [f'{x:.4f}' for x in metrics_robust['manhattan']]
    })
    
    return euc_comparison, man_comparison


if __name__ == '__main__':
    # Example usage
    from data_sample import load_sample_data
    
    print("=" * 80)
    print("PREPROCESSING PIPELINE DEMO")
    print("=" * 80)
    
    # Load data
    data = load_sample_data()
    print("\nRaw Data:")
    print(data)
    
    # Create and apply preprocessor
    preprocessor = create_preprocessor()
    transformed = preprocessor.fit_transform(data)
    
    print(f"\n\nTransformed Data Shape: {transformed.shape}")
    print("First 3 rows (transformed):")
    print(transformed[:3])
    
    # Get feature names
    feature_names = preprocessor.get_feature_names_out()
    print(f"\nFeature Names:\n{list(feature_names)}")
    
    # Distance comparison
    print("\n" + "=" * 80)
    print("DISTANCE COMPARISON")
    print("=" * 80)
    
    data_numeric = data[['Income', 'Hours_Worked']]
    euc_comp, man_comp = create_comparison_dataframe(data_numeric)
    
    print("\nEuclidean Distances:")
    print(euc_comp.to_string(index=False))
    
    print("\nManhattan Distances:")
    print(man_comp.to_string(index=False))
