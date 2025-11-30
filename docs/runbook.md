# Fraud Detection System - Operational Runbook

## Quick Reference

| Task | Command | Frequency |
|------|---------|-----------|
| Start All Services | `docker-compose -f docker/docker-compose-mlflow.yml up -d` | As needed |
| Check System Health | Visit http://localhost:5000 (MLflow) | Daily |
| Run Tests | `pytest tests/ -v` | Before deployment |
| View Quality Report | `python src/data_pipeline/quality_check.py` | Weekly |

---

## 1. System Startup

### 1.1 Complete System Startup

**Start MLflow Server**:
```powershell
cd docker
docker-compose -f docker-compose-mlflow.yml up -d
```

**Verify Services**:
```powershell
# Check MLflow
curl http://localhost:5000

# Check containers
docker ps
```

**Expected Output**: MLflow server running on port 5000

---

### 1.2 Run Data Pipeline

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Ingest data
python src/data_pipeline/ingest.py --input data/raw/Fraud_Data.csv

# Validate
python src/data_pipeline/validate.py --data data/processed/fraud_data_latest.parquet

# Quality check
python src/data_pipeline/quality_check.py --data data/processed/fraud_data_latest.parquet
```

---

## 2. Model Training

### 2.1 Feature Engineering

```powershell
# Run from project root with venv active
python -c "
from src.features.engineer import FeatureEngineer
import pandas as pd

df = pd.read_parquet('data/processed/fraud_data_latest.parquet')
engineer = FeatureEngineer()
df_featured = engineer.fit_transform(df)
df_featured.to_parquet('data/processed/features_v1.parquet')
engineer.save('artifacts/models/feature_engineer.pkl')
print(f'Created {len(engineer.get_feature_names())} features')
"
```

### 2.2 Train Models

```powershell
python src/models/train_pipeline.py \
  --data-path data/processed/features_v1.parquet \
  --model-types logistic,xgboost \
  --n-folds 5 \
  --cost-fp 5 \
  --cost-fn 100
```

**Expected Duration**: 5-10 minutes

**Outputs**:
- `artifacts/models/logistic_model.pkl`
- `artifacts/models/xgboost_model.pkl`  
- `artifacts/training_results.json`
- Evaluation plots in `artifacts/evaluation/`

---

## 3. Daily Operations

### 3.1 Health Checks

**System Health**:
```powershell
# Check if MLflow is running
curl http://localhost:5000/health

# Check test suite
pytest tests/ -v --tb=short
```

**Quality Gate**:
```powershell
python src/data_pipeline/quality_gate.py \
  --data-path data/processed/fraud_data_latest.parquet \
  --schema-path data/schema/fraud_schema.json
```

**Expected**: All checks should pass (exit code 0)

---

### 3.2 Monitoring

**Check Model Performance**:
```powershell
# View training results
cat artifacts/training_results.json

# Check latest metrics
python -c "
import json
with open('artifacts/training_results.json') as f:
    results = json.load(f)
    for model, metrics in results.items():
        print(f\"{model}: AUC={metrics['test_metrics']['auc']:.4f}\")
"
```

---

## 4. Troubleshooting

### 4.1 Common Issues

**Issue: MLflow won't start**
```powershell
# Check if port 5000 is in use
netstat -ano | findstr :5000

# Kill process if needed
taskkill /PID <process_id> /F

# Restart MLflow
docker-compose -f docker/docker-compose-mlflow.yml restart
```

**Issue: Tests failing**
```powershell
# Run specific test
pytest tests/test_features.py::TestTemporalFeatures -v

# View detailed output
pytest tests/ -v -s --tb=long
```

**Issue: Import errors**
```powershell
# Ensure in project root
cd "d:\Zuu crew\Projects\Hackathon project\fraud-detection-system"

# Activate venv
.\venv\Scripts\Activate.ps1

# Verify Python path
python -c "import sys; print('\n'.join(sys.path))"
```

---

## 5. Backup & Recovery

### 5.1 Backup

```powershell
# Backup models
$date = Get-Date -Format "yyyyMMdd"
Compress-Archive -Path artifacts/models/* -DestinationPath "backups/models_$date.zip"

# Backup data
Compress-Archive -Path data/processed/* -DestinationPath "backups/data_$date.zip"

# Backup MLflow
Compress-Archive -Path mlruns/* -DestinationPath "backups/mlruns_$date.zip"
```

### 5.2 Recovery

```powershell
# Restore from backup
Expand-Archive -Path backups/models_20241128.zip -DestinationPath artifacts/models/
```

---

## 6. Maintenance

### 6.1 Weekly Tasks

**Model Retraining** (Every Monday):
```powershell
# Re-run training pipeline
python src/models/train_pipeline.py \
  --data-path data/processed/features_v1.parquet \
  --model-types xgboost
```

**Quality Review**:
```powershell
# Generate quality report
python src/data_pipeline/quality_check.py \
  --data data/processed/fraud_data_latest.parquet

# Review output in artifacts/evaluation/
```

### 6.2 Monthly Tasks

**Cleanup**:
```powershell
# Remove old artifacts (>30 days)
Get-ChildItem artifacts/evaluation/ -Recurse | Where-Object {$_.LastWriteTime -lt (Get-Date).AddDays(-30)} | Remove-Item

# Docker cleanup
docker system prune -f
```

---

## 7. Performance Benchmarks

| Metric | Expected | Alert If |
|--------|----------|----------|
| Data Ingestion | < 30 seconds (150K rows) | > 60 seconds |
| Feature Engineering | < 45 seconds | > 90 seconds |
| Model Training | < 10 minutes | > 20 minutes |
| Model AUC | ≥ 0.75 | < 0.70 |
| Test Pass Rate | 100% | < 95% |

---

## 8. Key Files

| File | Purpose |
|------|---------|
| `data/processed/features_v1.parquet` | Latest featured dataset |
| `artifacts/models/xgboost_model.pkl` | Production model |
| `artifacts/models/feature_engineer.pkl` | Feature transformer |
| `artifacts/training_results.json` | Latest metrics |
| `mlruns/` | MLflow experiment tracking |

---

## 9. Contact

**Primary**: ML Team Lead  
**Secondary**: Data Engineering Team  
**Contact**: GitHub Issues for support
**Slack**: #fraud-detection

---

## Appendix: Useful Commands

```powershell
# View model info
python -c "
from src.models.fraud_model import FraudDetectionModel
model = FraudDetectionModel.load('artifacts/models/xgboost_model.pkl')
print(f'Model type: {model.model_type}')
print(f'Threshold: {model.optimal_threshold:.4f}')
print(f'Features: {len(model.feature_names)}')
"

# Test single prediction
python -c "
from src.models.fraud_model import FraudDetectionModel
import pandas as pd
import numpy as np

model = FraudDetectionModel.load('artifacts/models/xgboost_model.pkl')
X_test = pd.DataFrame(np.random.randn(1, len(model.feature_names)), columns=model.feature_names)
prob = model.predict_proba(X_test)
print(f'Fraud probability: {prob[0]:.4f}')
"

# Run integration test
pytest tests/test_integration.py -v -s
```
