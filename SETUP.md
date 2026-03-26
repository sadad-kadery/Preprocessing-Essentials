# 🚀 Quick Start Guide

Get started with the Preprocessing Essentials Project in 5 minutes!

## Option 1: Run the Main Script (Easiest)

```bash
# 1. Navigate to project directory
cd Preprocessing_Essentials_Project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the main script
python main.py
```

**Output**: Complete analysis with all steps executed and findings displayed.

---

## Option 2: Use as a Python Module (Reusable)

### Import and Use

```python
# Load data and create preprocessor
from data_sample import load_sample_data
from preprocessing_pipeline import create_preprocessor

# Step 1: Load data
data = load_sample_data()
print(data)

# Step 2: Create preprocessor
preprocessor = create_preprocessor()

# Step 3: Transform data
transformed_data = preprocessor.fit_transform(data)
print(f"Shape: {transformed_data.shape}")

# Step 4: Get feature names
feature_names = preprocessor.get_feature_names_out()
print(list(feature_names))
```

### Use Distance Analysis

```python
from preprocessing_pipeline import create_comparison_dataframe

# Get distance comparison for numeric columns
data_numeric = data[['Income', 'Hours_Worked']]
euc_comparison, man_comparison = create_comparison_dataframe(data_numeric)

print("Euclidean Distances:")
print(euc_comparison)

print("\nManhattan Distances:")
print(man_comparison)
```

---

## Option 3: Interactive Jupyter Notebook (Exploratory)

```bash
# 1. Install Jupyter (included in requirements.txt)
pip install -r requirements.txt

# 2. Start Jupyter
jupyter notebook

# 3. Open the provided notebook:
# Preprocessing_Essentials.ipynb
```

**Features**: Step-by-step execution, visualizations, real-time output

---

## Project Structure

```
Preprocessing_Essentials_Project/
├── README.md                          # Full documentation
├── SETUP.md                           # This file
├── CONTRIBUTING.md                    # Contribution guidelines
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
│
├── main.py                            # ⭐ Main executable
├── preprocessing_pipeline.py          # Reusable functions
├── data_sample.py                     # Sample dataset
│
├── sample_data.csv                    # Quick reference data
├── results_summary.md                 # Detailed analysis
└── .gitignore                         # Git configuration
```

---

## Installation Details

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Step-by-Step Installation

1. **Clone/Download the Project**
   ```bash
   git clone <repository-url>
   cd Preprocessing_Essentials_Project
   ```

2. **Create Virtual Environment** (Recommended)
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # Mac/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify Installation**
   ```bash
   python -c "import sklearn; print(f'scikit-learn {sklearn.__version__}')"
   ```

---

## Common Use Cases

### 1. See What Scaling Does

```python
from data_sample import load_sample_data
from preprocessing_pipeline import get_distance_metrics
import pandas as pd

data = load_sample_data()
numeric_cols = data[['Income', 'Hours_Worked']]

print("Before scaling:")
print(get_distance_metrics(numeric_cols.values, 'none')['euclidean'])

print("After standardization:")
print(get_distance_metrics(numeric_cols.values, 'standard')['euclidean'])

print("After robust scaling:")
print(get_distance_metrics(numeric_cols.values, 'robust')['euclidean'])
```

### 2. Use in Your Own Project

```python
from preprocessing_pipeline import create_preprocessor

# Create preprocessor once
preprocessor = create_preprocessor()

# Apply to your data
my_data = your_dataframe  # Must have same column structure
transformed = preprocessor.fit_transform(my_data)

# Use transformed data for models
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=2)
kmeans.fit(transformed)
```

### 3. Understand Encoding Impact

```python
from preprocessing_pipeline import create_preprocessor
from data_sample import load_sample_data

preprocessor = create_preprocessor()
data = load_sample_data()

# See what each transformer produces
transformer_list = preprocessor.transformers_
for name, transformer, columns in transformer_list:
    print(f"{name}: {columns}")
```

---

## Testing the Installation

Run this quick test to verify everything works:

```python
# test_installation.py
from data_sample import load_sample_data
from preprocessing_pipeline import create_preprocessor

try:
    # Load data
    data = load_sample_data()
    print("✓ Data loading successful")
    
    # Create preprocessor
    preprocessor = create_preprocessor()
    print("✓ Preprocessor creation successful")
    
    # Transform
    result = preprocessor.fit_transform(data)
    print(f"✓ Transformation successful: {result.shape}")
    
    print("\n✅ All tests passed! Installation is working correctly.")
except Exception as e:
    print(f"❌ Error: {e}")
```

Run with: `python test_installation.py`

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'sklearn'"

**Solution**:
```bash
pip install scikit-learn
```

### Issue: "Python version too old"

**Solution**:
```bash
# Check Python version
python --version

# If < 3.8, update Python at python.org
# Or use conda: conda create -n py38 python=3.8
```

### Issue: "Port already in use" (Jupyter)

**Solution**:
```bash
# Use different port
jupyter notebook --port=8889
```

### Issue: Data encoding errors

**Solution**:
```python
# If loading CSV with encoding issues:
import pandas as pd
data = pd.read_csv('sample_data.csv', encoding='utf-8')
```

---

## Next Steps

1. ✅ **Run** the main script to see it in action
   ```bash
   python main.py
   ```

2. 📚 **Read** the results_summary.md for detailed analysis

3. 🔧 **Modify** the code to understand how changes affect output

4. 🚀 **Use** the preprocessing functions in your own projects

---

## Documentation Index

- **README.md** - Full project overview and features
- **results_summary.md** - Detailed analysis and findings
- **CONTRIBUTING.md** - How to contribute
- **LICENSE** - MIT License terms
- **main.py** - Annotated main script
- **preprocessing_pipeline.py** - Reusable functions with docstrings

---

## Getting Help

1. Check the [README.md](README.md) for comprehensive documentation
2. Review [results_summary.md](results_summary.md) for detailed analysis
3. Look at code examples in `main.py` and `preprocessing_pipeline.py`
4. Read docstrings: `python -c "from data_sample import load_sample_data; help(load_sample_data)"`

---

## Tips & Tricks

### Tip 1: Quick Data Exploration
```python
from data_sample import load_sample_data, get_feature_descriptions
data = load_sample_data()
print(get_feature_descriptions())
```

### Tip 2: Reuse Preprocessor
```python
# Fit once
preprocessor.fit(training_data)

# Transform multiple times (test, new data)
train_transformed = preprocessor.transform(training_data)
test_transformed = preprocessor.transform(test_data)  # No re-fitting!
```

### Tip 3: Feature Names After Transformation
```python
feature_names = preprocessor.get_feature_names_out()
# Use with pandas DataFrame for better readability
import pandas as pd
df_transformed = pd.DataFrame(transformed, columns=feature_names)
```

---

**Happy preprocessing! 🎉**

For more details, see [README.md](README.md)
