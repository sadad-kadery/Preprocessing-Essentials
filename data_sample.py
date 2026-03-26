"""
Sample dataset loader for the Preprocessing Essentials project.
Contains employee data with mixed feature types (numerical, nominal, ordinal).
"""

import pandas as pd
import numpy as np


def load_sample_data():
    """
    Load the sample employee dataset.
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with 5 employees and mixed feature types:
        - Numerical: Income, Hours_Worked, Satisfaction_Score
        - Nominal: Department, Location
        - Ordinal: Experience_Level, Performance_Rating
    
    Notes:
    ------
    - Income has an extreme outlier (300k vs 25k-52k range)
    - This dataset is ideal for demonstrating scaling techniques
    """
    data = pd.DataFrame({
        'Income': [25000, 45000, 52000, 300000, 38000],
        'Hours_Worked': [35, 40, 45, 50, 38],
        'Satisfaction_Score': [2.5, 3.0, 3.8, 3.2, 2.8],
        
        'Department': ['Sales', 'IT', 'HR', 'Finance', 'Sales'],  # Nominal
        'Location': ['Dhaka', 'Chattogram', 'Dhaka', 'Rajshahi', 'Chattogram'],  # Nominal
        
        'Experience_Level': ['Junior', 'Mid', 'Senior', 'Mid', 'Junior'],  # Ordinal
        'Performance_Rating': ['Low', 'Good', 'Excellent', 'Good', 'Average']  # Ordinal
    })
    
    return data


def get_feature_descriptions():
    """
    Return descriptions of each feature.
    
    Returns:
    --------
    dict
        Dictionary with feature names as keys and descriptions as values
    """
    return {
        'Income': 'Annual salary in BDT (has extreme outlier)',
        'Hours_Worked': 'Weekly working hours (35-50 range)',
        'Satisfaction_Score': 'Job satisfaction on scale 1-5',
        'Department': 'Nominal - no inherent ordering',
        'Location': 'Nominal - different cities',
        'Experience_Level': 'Ordinal - Junior < Mid < Senior',
        'Performance_Rating': 'Ordinal - Low < Average < Good < Excellent'
    }


def get_preprocessing_config():
    """
    Return the preprocessing configuration for ColumnTransformer.
    
    Returns:
    --------
    dict
        Configuration with encoding and scaling specifications
    """
    return {
        'nominal_features': ['Department', 'Location'],
        'ordinal_features': {
            'Experience_Level': ['Junior', 'Mid', 'Senior'],
            'Performance_Rating': ['Low', 'Average', 'Good', 'Excellent']
        },
        'numeric_features': {
            'robust': ['Income', 'Hours_Worked'],
            'standard': ['Satisfaction_Score']
        }
    }


if __name__ == '__main__':
    # Example usage
    data = load_sample_data()
    print("Sample Dataset:")
    print(data)
    print(f"\nShape: {data.shape}")
    print(f"\nData types:\n{data.dtypes}")
    print(f"\nFeature descriptions:")
    for feature, desc in get_feature_descriptions().items():
        print(f"  {feature}: {desc}")
