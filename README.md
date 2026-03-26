[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
# Preprocessing Essentials: Encoding, Scaling & Distances

A comprehensive Machine Learning preprocessing project demonstrating feature encoding, scaling techniques, and distance metric analysis using scikit-learn's `ColumnTransformer`.

## 📋 Project Overview

This project showcases best practices for handling mixed data types in machine learning pipelines:
- **Categorical Encoding**: One-Hot Encoding (nominal) & Ordinal Encoding (ordinal)
- **Numerical Scaling**: Standardization, Robust Scaling, Min-Max Scaling
- **Distance Metrics**: Euclidean & Manhattan distance analysis before/after scaling
- **Pipeline Integration**: Using scikit-learn's `ColumnTransformer` for unified preprocessing

## 🎯 Key Concepts

### 1. Feature Encoding
- **Nominal Variables** (City, Department): Use One-Hot Encoding to avoid spurious ordering
- **Ordinal Variables** (Education, Performance): Use Ordinal Encoding to preserve natural ranking

### 2. Feature Scaling
- **Standardization (Z-score)**: For normally distributed features without extreme outliers
- **Robust Scaling**: For features with outliers (uses median & IQR)
- **Min-Max Scaling**: For bounded features with known ranges

### 3. Distance Metrics Impact
- **Before Scaling**: High-variance features (e.g., Income) dominate low-variance features (e.g., Hours)
- **After Scaling**: All features contribute equally to distance calculations
- **Result**: More balanced, interpretable models for distance-based algorithms (k-NN, k-Means)

## 📊 Dataset

Sample employee data with 5 rows and mixed feature types:
- **Numerical**: Income, Hours_Worked, Satisfaction_Score
- **Nominal**: Department, Location
- **Ordinal**: Experience_Level, Performance_Rating

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Usage

**Option 1: Run the Python script**
```bash
python main.py
```

**Option 2: Import the preprocessing module**
```python
from preprocessing_pipeline import create_preprocessor
from data_sample import load_sample_data

# Load data
data = load_sample_data()

# Create preprocessor
preprocessor = create_preprocessor()

# Apply transformation
transformed = preprocessor.fit_transform(data)
```

**Option 3: Interactive Jupyter Notebook**
```bash
jupyter notebook Preprocessing_Essentials.ipynb
```

## 📈 Results Summary

### Distance Comparison (before vs after scaling)

#### Euclidean Distances
| Pair | Before Scaling | After Standardization | After Robust |
|------|----------------|-----------------------|--------------|
| P1-P2 | 20000.01 | 1.1547 | 0.4167 |
| P1-P3 | 27000.02 | 1.6822 | 0.5833 |
| P2-P3 | 7000.04 | 0.5774 | 0.1667 |

#### Manhattan Distances
| Pair | Before Scaling | After Standardization | After Robust |
|------|----------------|-----------------------|--------------|
| P1-P2 | 20010 | 1.7832 | 0.66 |
| P1-P3 | 27010 | 2.4789 | 0.99 |
| P2-P3 | 7000 | 0.7958 | 0.33 |

### Key Findings

✅ **Robust Scaling handles outliers best** (300k income outlier preserved without compressing normal range)

✅ **Scaling changes proximity relationships** (both features now equally weighted in distance calculations)

✅ **Essential for distance-based algorithms** (k-NN, k-Means) where feature normalization is critical for fair comparisons

## 📁 Project Structure

```
Preprocessing_Essentials_Project/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── main.py                             # Main executable script
├── preprocessing_pipeline.py           # Reusable preprocessing module
├── data_sample.py                      # Sample dataset loader
├── Preprocessing_Essentials.ipynb     # Interactive Jupyter notebook
├── results_summary.md                  # Detailed results & analysis
└── .gitignore                          # Git ignore configuration
```

## 🔧 Core Components

### ColumnTransformer Setup

```python
preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', OneHotEncoder(sparse_output=False, drop='first'), 
         ['Department', 'Location']),
        ('ordinal_exp', OrdinalEncoder(categories=[['Junior', 'Mid', 'Senior']]), 
         ['Experience_Level']),
        ('ordinal_perf', OrdinalEncoder(categories=[['Low', 'Average', 'Good', 'Excellent']]), 
         ['Performance_Rating']),
        ('robust', RobustScaler(), 
         ['Income', 'Hours_Worked']),
        ('standard', StandardScaler(), 
         ['Satisfaction_Score'])
    ]
)
```

### Transformation Pipeline

1. **Input**: Raw mixed-type DataFrame
2. **Encoding**: Convert categorical variables to numeric
3. **Scaling**: Normalize numeric features
4. **Output**: Unified 2D array ready for ML models

## 💡 Why This Matters

For distance-based machine learning algorithms:
- **Without scaling**: Income (0-300k range) drowns out Hours_Worked (35-50 range)
- **With scaling**: Both features contribute meaningfully to distance calculations
- **Impact**: Prevents biased clustering/classification and enables fair feature importance

## 📚 Learning Resources

- [scikit-learn ColumnTransformer](https://scikit-learn.org/stable/modules/compose.html#columntransformer)
- [Feature Scaling in ML](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Encoding Categorical Variables](https://scikit-learn.org/stable/modules/preprocessing.html#encoding-categorical-features)
- [Distance Metrics](https://scikit-learn.org/stable/modules/metrics.html)

## 📝 License

This project is part of the Phitron AIML Course - Week 01, Module 03.

## ✨ Author

Created as part of Machine Learning fundamentals training.

---

**Star ⭐ this repo if you found it helpful!**
