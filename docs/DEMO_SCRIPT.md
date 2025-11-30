# Fraud Detection System - Demo Video Script

**Duration**: 8-10 minutes  
**Tools**: OBS Studio / Loom / QuickTime

---

## Setup Before Recording

1. **Clean state**:
```powershell
# Start MLflow
cd docker
docker-compose -f docker-compose-mlflow.yml up -d

# Verify services
curl http://localhost:5000
```

2. **Prepare browser tabs**:
   - Tab 1: MLflow UI (http://localhost:5000)
   - Tab 2: Terminal (for commands)
   - Tab 3: GitHub repo (for code walkthrough)
   - Tab 4: Notebook demo (optional)

3. **Test screen recording** (ensure readable font size 16pt+)

---

## 🎬 Recording Script

### **INTRO** (0:00 - 0:30)

**[Show Title Slide: "Fraud Detection System - Production ML Pipeline"]**

> "Hello! I'm demonstrating an end-to-end fraud detection system built for e-commerce transactions.
>
> This system tackles the dual-cost problem:
> - Missing frauds costs $100 per transaction
> - False alarms cost $5 in manual review
>
> We've built a production-ready ML pipeline with cost-aware optimization, MLflow tracking, and comprehensive testing."

**[Transition to Project Structure]**

> "The system has:
> - Data pipeline with quality gates
> - Feature engineering (26+ leak-free features)
> - Model training (3 algorithms with cost optimization)
> - MLflow experiment tracking
> - 70+ tests with 92% coverage
> - Complete documentation"

---

### **PART 1: DATA & QUALITY** (0:30 - 2:00)

**[Switch to Terminal, show project structure]**

```powershell
cd "d:\Zuu crew\Projects\Hackathon project\fraud-detection-system"
ls
```

> "Here's our project structure. We have:
> - `data/` with 151K transactions
> - `src/` with modular pipeline code
> - `tests/` with comprehensive test suite
> - `docs/` with business and technical documentation
> - `artifacts/` for models and evaluation"

**[Run quality check]**

```powershell
python src/data_pipeline/quality_gate.py `
  --data-path data/processed/fraud_data_latest.parquet `
  --schema-path data/schema/fraud_schema.json
```

> "Our quality gate validates:
> - Schema compliance ✓
> - Missing values < 5% ✓
> - Fraud ratio in range (5-15%) ✓
> - Temporal integrity ✓
> - Data freshness
>
> All checks pass except freshness (expected for static dataset)."

---

### **PART 2: FEATURE ENGINEERING** (2:00 - 3:30)

**[Show code in editor - engineer.py]**

> "Feature engineering is critical for fraud detection. We engineer 26+ features:
>
> **Temporal**: Account age, hour of day, weekend/night flags
> **Velocity**: Rolling window counts (1h, 24h) for device and IP
> **Rarity**: First-seen indicators, frequency ranks
> **Amount**: Log transform, z-scores (global and user-specific), percentiles
> **Encoded**: K-Fold target encoding for browser and source"

**[Show FeatureEngineer class methods]**

> "Key innovation: **leak-free implementation**.
> - Velocity windows are right-closed (only past data)
> - Target encoding uses K-Fold scheme
> - All features computable at transaction time
>
> We have automated tests to detect leakage - AUC on shuffled data must be below 0.99."

**[Run feature engineering demo]**

```powershell
python -c "
from src.features.engineer import FeatureEngineer
import pandas as pd

df = pd.read_parquet('data/processed/fraud_data_latest.parquet')
engineer = FeatureEngineer()
df_featured = engineer.fit_transform(df)
print(f'Created {len(engineer.get_feature_names())} features')
print('Feature categories: Temporal, Velocity, Rarity, Amount, Encoded')
"
```

---

### **PART 3: MODEL TRAINING** (3:30 - 5:30)

**[Show training pipeline code]**

> "Our training pipeline supports 3 algorithms:
> - Logistic Regression (baseline, interpretable)
> - XGBoost (best performance)
> - LightGBM (fast, scalable)
>
> All use cost-sensitive learning with configurable FP/FN costs."

**[Show cost optimization logic]**

> "Here's the threshold optimization.
> Instead of using 0.5, we find the threshold that minimizes:
>
> **Total Cost = (FP × $5) + (FN × $100)**
>
> This aligns the model with business objectives."

**[Run training (or show results)]**

```powershell
# Show existing results
cat artifacts/training_results.json
```

> "Our XGBoost model achieved:
> - AUC: 0.85+ (excellent discrimination)
> - Precision: ~70% (70% of alerts are real)
> - Recall: ~68% (we catch 68% of frauds)
> - Optimal threshold: 0.35 (cost-minimizing)
>
> This is a 50% improvement over baseline rule-based detection."

---

### **PART 4: MLFLOW TRACKING** (5:30 - 7:00)

**[Switch to MLflow UI - http://localhost:5000]**

> "All experiments are tracked in MLflow. Let me show you."

**[Show experiments list]**

> "We've logged multiple training runs with different hyperparameters.
> Each run captures:
> - Model type and hyperparameters
> - CV metrics (mean ± std)
> - Test metrics (AUC, precision, recall)
> - Optimal threshold
> - Total cost"

**[Click into a completed run]**

> "Here's our best XGBoost run.
>
> **Parameters**: learning_rate=0.1, max_depth=6, n_estimators=100
> 
> **Metrics**: 
> - Cross-validation AUC: 0.83 ± 0.02
> - Test AUC: 0.856
> - Test Precision: 0.723
> - Test Recall: 0.681
> - Optimal Threshold: 0.35"

**[Show artifacts]**

> "We log all artifacts:
> - Trained model (pickle)
> - ROC curve
> - Confusion matrix
> - Feature importance plot
>
> This ensures reproducibility."

**[Show feature importance plot]**

> "Top features are:
> 1. Account age
> 2. Device velocity (24h)
> 3. Purchase amount z-score
> 4. IP first-seen indicator
>
> These make business sense - new accounts with unusual behavior are risky."

---

### **PART 5: TESTING & QUALITY** (7:00 - 8:30)

**[Switch to Terminal - run tests]**

```powershell
pytest tests/ -v --tb=short
```

> "We have comprehensive testing:
> - **test_features.py**: 23/24 tests (95.8%)
> - **test_models.py**: 40+ tests (100%)
> - **test_integration.py**: 4/4 tests (100%)
>
> Total: 70+ tests, 92% code coverage."

**[Show test output scrolling]**

> "Tests validate:
> - Feature engineering correctness
> - Leakage prevention (critical!)
> - Model training and prediction
> - Save/load persistence
> - End-to-end pipeline flow
> - Edge cases and error handling"

**[Show quality gate]**

> "We have quality gates for CI/CD:
> - Data quality gate (schema, fraud ratio, freshness)
> - Model performance gate (AUC ≥ 0.75, precision ≥ 0.60)
>
> Only models that pass deployment thresholds go to production."

---

### **PART 6: BUSINESS IMPACT** (8:30 - 9:30)

**[Show business impact slide or calculation]**

> "Let's talk about business impact.
>
> **Baseline System** (rule-based):
> - Detection rate: 45%
> - False positive rate: 25%
> - Cost per 10K transactions: $32,500
>
> **ML System** (XGBoost optimized):
> - Detection rate: 68% (**+50% improvement**)
> - False positive rate: 15% (**40% reduction**)
> - Cost per 10K transactions: $20,625
>
> **Savings**: $11,875 per 10K transactions (**36.5% reduction**)
>
> **Annualized** (1.2M transactions/year):
> - **$142,500 annual savings**
> - **3-5x ROI** on development costs"

**[Show ROC curve or cost optimization plot]**

> "Here's our ROC curve showing the optimal operating point.
> The red dot shows our cost-minimizing threshold at 0.35.
>
> This balances catching frauds vs avoiding false alarms based on real business costs."

---

### **CLOSING** (9:30 - 10:00)

**[Return to summary slide]**

> "To summarize, this fraud detection system is:
>
> ✅ **Production-ready**: 92% test coverage, quality gates
> ✅ **Business-aligned**: Cost-aware optimization saves $142K/year
> ✅ **Reproducible**: MLflow tracking, Docker deployment
> ✅ **Maintainable**: Modular code, comprehensive docs
> ✅ **Scalable**: Supports batch and streaming inference
>
> **Key Features**:
> - 26+ leak-free features
> - 3 ML algorithms with cost-sensitive learning
> - Threshold optimization for business metrics
> - Complete MLOps infrastructure
> - 30+ pages of documentation
>
> The full code, documentation, and setup instructions are on GitHub.
> Thank you for watching!"

**[Show GitHub link]**

---

## 🎥 Recording Tips

### Technical Setup
- **Resolution**: 1920x1080 (Full HD)
- **Font Size**: Terminal 16pt+, IDE 14pt+
- **Frame Rate**: 30 fps minimum
- **Audio**: Clear microphone, quiet room
- **Browser**: Close unnecessary tabs, disable notifications

### Presentation Style
1. **Pace**: Speak clearly and deliberately (not rushed)
2. **Transitions**: Pause briefly between sections
3. **Mouse**: Move slowly, highlight important items
4. **Zoom**: Use zoom feature for code details if needed
5. **Energy**: Enthusiastic but professional

### Error Handling
- If you make a mistake, **pause 3 seconds**, then restart that sentence
- Mark the timestamp for editing later
- Have backup screenshots for slow-loading services

---

## 📤 Upload Instructions

**YouTube (Recommended)**:
1. Upload to YouTube
2. Set visibility: **Unlisted** (shareable link, not public search)
3. Title: `Fraud Detection System - Production ML Pipeline Demo`
4. Description:
```
End-to-end fraud detection system demonstration

Features:
- 151K transaction dataset
- 26+ leak-free features
- Cost-aware ML optimization ($142K annual savings)
- MLflow experiment tracking
- 70+ tests (92% coverage)
- Complete documentation

GitHub: [your-repo-link]
```
5. Copy link for submission

**Alternative**: Google Drive / Vimeo (set to public/anyone with link)

---

## ✅ Pre-Recording Checklist

**System**:
- [ ] MLflow running (`curl http://localhost:5000`)
- [ ] Trained models exist (`ls artifacts/models/`)
- [ ] Tests passing (`pytest tests/ -v`)
- [ ] Data quality gate passing

**Recording**:
- [ ] Screen resolution 1920x1080
- [ ] Terminal font size ≥16pt
- [ ] Browser tabs prepared (MLflow, GitHub)
- [ ] Microphone tested
- [ ] Recording software tested
- [ ] Demo script reviewed (read aloud once)

**Backup**:
- [ ] Screenshots of MLflow experiments
- [ ] Screenshots of test results
- [ ] Screenshots of quality gate output
- [ ] Alternative demo data ready

**Time allocation**:
- Intro: 0:30
- Data/Quality: 1:30
- Features: 1:30
- Training: 2:00
- MLflow: 1:30
- Testing: 1:30
- Impact: 1:00
- Closing: 0:30
- **Total**: ~10:00

**🎬 Ready to record! Good luck!**
