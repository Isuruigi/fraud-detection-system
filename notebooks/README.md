# Notebooks

This directory contains Jupyter notebooks for exploratory data analysis and system demonstration.

## Available Notebooks

### 📊 `01_fraud_detection_demo.ipynb`
**Purpose**: Complete end-to-end demonstration of the fraud detection pipeline

**Contents**:
1. **Data Loading**: Load and inspect 151K transactions
2. **Quality Analysis**: Comprehensive data quality checks
3. **Feature Engineering**: Create 26+ leak-free features
4. **Model Training**: Train XGBoost with cost-sensitive learning
5. **Evaluation**: Calculate AUC, precision, recall, F1
6. **Business Impact**: ROI analysis and cost savings
7. **Visualizations**: ROC curves, feature importance, confusion matrices

**Usage**:
```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install Jupyter (if not already installed)
pip install jupyter ipykernel

# Start Jupyter
jupyter notebook notebooks/01_fraud_detection_demo.ipynb
```

**Expected Runtime**: 3-5 minutes (full execution)

---

## Creating New Notebooks

To add new analysis notebooks:

1. **Create notebook** in this directory
2. **Add kernel**: Use the project's venv kernel
3. **Add to .gitignore** (optional, if contains sensitive data)
4. **Document** in this README

---

## Best Practices

### Code Organization
- Import all dependencies in first cell
- Add markdown headers for each section
- Include print statements for progress tracking
- Clear output before committing (optional)

### Data Handling
- Use relative paths from project root
- Load from `data/processed/` (not raw)
- Save outputs to `artifacts/`

### Reproducibility
- Set random seeds (`random_state=42`)
- Document package versions
- Use same environment as production code

---

## Notebook Index

| Notebook | Purpose | Status |
|----------|---------|--------|
| `01_fraud_detection_demo.ipynb` | End-to-end demo | ✅ Ready |

**Note**: The demo notebook includes basic structure. You can expand it by running cells and adding:
- Data loading and exploration
- Feature engineering demonstration
- Model training and evaluation
- Business impact analysis
- Visualizations (ROC curves, confusion matrices, feature importance)

---

## Troubleshooting

**Issue**: Kernel not found  
**Fix**: 
```powershell
python -m ipykernel install --user --name fraud-detection --display-name "Python (fraud-detection)"
```

**Issue**: Import errors  
**Fix**: Ensure you're in project root and venv is activated

**Issue**: Out of memory  
**Fix**: Use `df.sample(frac=0.1)` for quick iterations

---

## Notes

- Notebooks are for **exploration and demonstration only**
- Production code is in `src/` directory
- Models trained in notebooks should be retrained via `train_pipeline.py` for production
- Notebooks may be excluded from version control (add to .gitignore if desired)
