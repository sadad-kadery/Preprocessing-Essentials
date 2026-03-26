# Contributing to Preprocessing Essentials Project

Thank you for your interest in contributing! This document provides guidelines and instructions.

## 📋 Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Report issues professionally

## 🐛 Reporting Issues

Before reporting, please:
1. Check existing issues to avoid duplicates
2. Use clear, descriptive titles
3. Include minimal code reproduction
4. Specify your environment (OS, Python version, scikit-learn version)

### Issue Template
```
## Description
Brief description of the issue

## Steps to Reproduce
1. Load data...
2. Apply scaler...
3. Get error...

## Expected Behavior
What should happen

## Actual Behavior
What actually happened

## Environment
- OS: Windows/Mac/Linux
- Python: 3.8/3.9/3.10
- scikit-learn: 1.0/1.1
```

## 💻 Development Setup

1. **Fork the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/Preprocessing_Essentials_Project.git
   cd Preprocessing_Essentials_Project
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   pip install pytest black flake8  # development tools
   ```

4. **Create feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

## 🔧 Making Changes

### Code Style
- Follow PEP 8 guidelines
- Use descriptive variable names
- Add docstrings to functions
- Maximum 80 characters per line (comments/docstrings: 79)

### Testing
```bash
# Run tests
pytest

# Check code style
flake8 *.py
black --check *.py

# Format code
black *.py
```

### Commit Messages
```
Format: Type: Brief description

Types: feat, fix, docs, style, refactor, test, chore

Examples:
- feat: Add support for MinMaxScaler in comparison
- fix: Handle missing values in robust scaling
- docs: Update installation instructions
- refactor: Simplify distance calculation logic
```

## 📝 Documentation

When adding features:
1. Update `README.md` if user-facing
2. Add docstrings to new functions
3. Include usage examples
4. Update `results_summary.md` if relevant

### Docstring Format
```python
def my_function(param1, param2):
    """
    Brief one-line description.
    
    More detailed explanation if needed.
    
    Parameters:
    -----------
    param1 : type
        Description of param1
    param2 : type
        Description of param2
    
    Returns:
    --------
    type
        Description of return value
    
    Examples:
    --------
    >>> result = my_function(1, 2)
    >>> print(result)
    3
    """
```

## 🚀 Submitting Changes

1. **Ensure tests pass**
   ```bash
   pytest
   ```

2. **Ensure code style compliance**
   ```bash
   black *.py
   flake8 *.py
   ```

3. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```

4. **Create Pull Request**
   - Clear title and description
   - Reference any related issues
   - Explain what changed and why

### PR Template
```markdown
## Description
What does this PR do?

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Code refactor

## Related Issues
Closes #<issue_number>

## Changes Made
- Change 1
- Change 2

## Testing
How was this tested?

## Screenshots (if applicable)
```

## 🎯 Areas for Contribution

### Known Improvements
- [ ] Add support for more scalers (PowerTransformer, QuantileTransformer)
- [ ] Create visualization module for scaling effects
- [ ] Add more sample datasets
- [ ] Performance benchmarking
- [ ] Multilingual documentation

### Documentation
- Examples for different use cases
- Video tutorials
- Interactive notebooks
- Real-world case studies

### Testing
- Unit tests for each scaler
- Integration tests for ColumnTransformer
- Edge case handling
- Performance tests

## ❓ Questions?

- Check existing documentation
- Search GitHub issues
- Open a discussion or issue

## 📜 License

By contributing, you agree that your contributions will be licensed under the same license as the project.

---

Thank you for contributing! 🙏
