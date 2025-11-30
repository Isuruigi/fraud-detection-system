# Fraud Detection System - Architecture Documentation

## System Overview

**End-to-end ML system** with three operational modes:

1. **Batch Training**: Weekly model training with MLflow tracking
2. **Batch Inference**: 6-hourly fraud scoring of transaction batches  
3. **Real-time Streaming**: Sub-100ms fraud detection on live events (Kafka)

**Technology Stack**:
- **ML**: Python, scikit-learn, XGBoost, LightGBM
- **MLOps**: MLflow (experiment tracking, model registry)
- **Orchestration**: Apache Airflow (DAG-based workflows)
- **Streaming**: Apache Kafka (real-time inference)
- **Infrastructure**: Docker Compose (local), Kubernetes (production)

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                   FRAUD DETECTION SYSTEM                        │
└─────────────────────────────────────────────────────────────────┘

┌──────────────────────┐
│   Data Sources       │
│  - Transaction DB    │
│  - User Events       │
│  - Device Logs       │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────────┐
│              DATA PIPELINE (Airflow - Daily)                 │
│  ┌────────┐    ┌──────────┐    ┌──────────┐   ┌─────────┐  │
│  │ Ingest │ -> │ Validate │ -> │ Features │-> │ Curated │  │
│  └────────┘    └──────────┘    └──────────┘   └─────────┘  │
└────────────────────────────┬─────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────┐
│            TRAINING PIPELINE (Airflow - Weekly)              │
│  ┌────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐  │
│  │ Split  │-> │ Train CV │-> │ Evaluate │-> │ Register │  │
│  └────────┘   └──────────┘   └──────────┘   └──────────┘  │
│                      │                            │          │
│                      └─────────── MLflow ─────────┘          │
└────────────────────────────┬─────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                    MODEL REGISTRY (MLflow)                   │
│        Production | Staging | Archived Models                │
└──────────────┬───────────────────────┬───────────────────────┘
               │                       │
               ▼                       ▼
┌──────────────────────┐     ┌──────────────────────────────┐
│  BATCH INFERENCE     │     │   STREAMING INFERENCE        │
│  (Airflow 6-hourly)  │     │   (Kafka Real-time)          │
│                      │     │                              │
│  ┌──────────┐       │     │  ┌──────────┐    ┌────────┐ │
│  │Load Model│       │     │  │ Producer │ -> │ Kafka  │ │
│  └────┬─────┘       │     │  └──────────┘    └───┬────┘ │
│       │             │     │                       │       │
│  ┌────▼──────┐     │     │  ┌────────────────────▼────┐ │
│  │ Feature   │     │     │  │ Inference Consumer      │ │
│  │ Engineer  │     │     │  │ (Real-time Scoring)     │ │
│  └────┬──────┘     │     │  └────────┬────────────────┘ │
│       │             │     │           │                   │
│  ┌────▼─────┐      │     │  ┌────────▼─────────────┐    │
│  │ Predict  │      │     │  │ Analytics Consumer   │    │
│  └────┬─────┘      │     │  │ (Aggregations)       │    │
│       │             │     │  └──────────────────────┘    │
└───────┼─────────────┘     └──────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│                    PREDICTIONS & ALERTS                      │
│  - Batch CSV Files       - Real-time Kafka Topics           │
│  - Fraud Alerts          - Analytics Dashboards             │
└──────────────────────────────────────────────────────────────┘
```

---

## Component Details

### 1. Data Pipeline (Airflow DAG)

**Schedule**: Daily @ midnight  
**Purpose**: Transform raw transactions into ML-ready features

**Tasks**:

1. **`ingest_data`**: Load raw CSV/database  
   - Input: `data/raw/Fraud_Data.csv`
   - Output: `data/processed/fraud_data_latest.parquet`
   - Validation: Row count, encoding handling

2. **`validate_schema`**: Quality gates  
   - Schema compliance (JSON schema)
   - Temporal integrity (signup ≤ purchase)
   - Value ranges (positive amounts, valid ages)
   - **Fail pipeline** if validation fails

3. **`check_quality`**: Data quality metrics  
   - Missing values threshold (< 5%)
   - Fraud ratio range (5-15%)
   - Duplicate detection
   - Log to MLflow as preprocessing run

4. **`engineer_features`**: Feature engineering  
   - Temporal: account age, hour, day, weekend, night
   - Velocity: device/IP transaction counts (1h, 24h windows)
   - Rarity: first-seen flags, frequency ranks
   - Amount: log, z-scores, percentiles
   - Target encoding: browser/source fraud rates (K-Fold)
   - Output: `data/processed/features_{date}.parquet`

5. **`export_curated`**: Blessed dataset  
   - Copy to `data/processed/features_v1.parquet`
   - This becomes training input

**Dependencies**: `ingest → validate → quality → features → export`

---

### 2. Training Pipeline (Airflow DAG)

**Schedule**: Weekly (Sunday @ 2 AM)  
**Purpose**: Train and register fraud detection models

**Tasks**:

1. **`wait_for_data`**: ExternalTaskSensor  
   - Wait for `data_pipeline_dag.export_curated` to complete
   - Timeout: 1 hour

2. **`load_curated_data`**: Train/test split  
   - **Time-based split** (80/20) to prevent leakage
   - Stratified by fraud ratio
   - Save: `train_set.parquet`, `test_set.parquet`

3. **`train_logistic_model`** (parallel):  
   - 5-fold TimeSeriesSplit CV
   - Cost-aware class weights
   - Threshold optimization
   - **Log to MLflow**: params, metrics, model artifact

4. **`train_xgboost_model`** (parallel):  
   - 5-fold TimeSeriesSplit CV
   - `scale_pos_weight` = FN_cost / FP_cost
   - Hyperparameter tuning (learning rate, max_depth)
   - **Log to MLflow**: params, metrics, model artifact

5. **`evaluate_models`**: Model comparison  
   - Load all trained models
   - Evaluate on test set
   - Generate: ROC curves, confusion matrices, feature importance
   - Save comparison report

6. **`promote_best_model`**: MLflow registry  
   - Find best model by AUC
   - Archive current Production model
   - **Promote to Production** stage
   - Log version change

**Dependencies**: `wait → load → [logistic, xgboost] → evaluate → promote`

---

### 3. MLflow Integration

**Components**:

| Component | Purpose | Storage |
|-----------|---------|---------|
| **Tracking Server** | Log experiments, runs, metrics | `mlruns/` directory |
| **Model Registry** | Version control, stage management | SQLite backend |
| **Artifact Store** | Models, plots, reports | `artifacts/` directory |

**Logged Information per Training Run**:

**Parameters**:
- `model_type`: logistic, xgboost, lightgbm
- `cost_fp`, `cost_fn`: Cost matrix
- `n_cv_folds`: Cross-validation folds
- Hyperparameters (learning_rate, max_depth, etc.)

**Metrics**:
- CV metrics: `cv_mean_auc`, `cv_std_auc`, `cv_mean_precision`, etc.
- Test metrics: `test_auc`, `test_precision`, `test_recall`, `test_f1`
- `optimal_threshold`: Cost-minimizing decision threshold
- `total_cost`: Expected cost on test set

**Artifacts**:
- `model.pkl`: Pickled model
- `roc_curve.png`: ROC curve plot
- `confusion_matrix.png`: Confusion matrix heatmap
- `feature_importance.png`: Top 15 features

**Model Stages**:
- **None**: Newly trained
- **Staging**: Undergoing validation
- **Production**: Live, serving predictions
- **Archived**: Deprecated

---

### 4. Batch Inference (Airflow DAG)

**Schedule**: Every 6 hours  
**Purpose**: Score queued transactions in batches

**Tasks**:

1. **`load_production_model`**: Get latest from MLflow Production stage
2. **`load_new_transactions`**: Read from `data/inference/new_transactions.csv`
3. **`engineer_features`**: Apply feature transforms (no fit, only transform)
4. **`generate_predictions`**: Predict fraud probabilities + labels
5. **`generate_summary`**: Fraud rate, high-risk count, total value at risk
6. **`export_results`**: Save to `data/inference/predictions_{date}.csv`

**Output Format**:
```csv
user_id,purchase_time,purchase_value,fraud_probability,fraud_prediction,risk_level
12345,2024-11-30T10:30:00,125.50,0.85,1,High
67890,2024-11-30T10:31:00,42.00,0.12,0,Low
```

---

### 5. Streaming Inference (Kafka)

**Purpose**: Real-time fraud detection on live transactions

**Architecture**:

```
Producer -> Kafka (purchases) -> Inference Consumer -> Kafka (fraud_scores) -> Analytics Consumer
```

**Components**:

**a) Producer** (`src/streaming/producer.py`):
- Reads historical data
- Publishes to `purchases` topic
- Rate-limited (e.g., 10 events/sec for testing)
- Format: JSON with transaction details

**b) Inference Consumer** (`src/streaming/inference_consumer.py`):
- Consumes from `purchases` topic
- Loads Production model from MLflow
- Engineers features in real-time (maintains rolling window state)
- Predicts fraud probability
- Publishes to `fraud_scores` topic
- **Latency target**: < 100ms per event

**c) Analytics Consumer** (`src/streaming/analytics_consumer.py`):
- Consumes from `fraud_scores` topic
- Aggregates hourly metrics:
  - Total transactions, fraud alerts, fraud rate
  - Top suspicious devices/IPs
  - High-risk transaction list
- Exports to CSV for dashboard ingestion

**Kafka Topics**:

| Topic | Schema | Purpose |
|-------|--------|---------|
| `purchases` | Transaction JSON | Raw events |
| `fraud_scores` | Scored transaction JSON | Fraud probabilities |
| `fraud_alerts` | High-risk alerts | Urgent review queue |

---

## Data Schemas

### Transaction Schema (Input)

```json
{
  "user_id": "integer",
  "signup_time": "ISO 8601 datetime",
  "purchase_time": "ISO 8601 datetime",
  "purchase_value": "float",
  "device_id": "string",
  "ip_address": "string",
  "browser": "string (Chrome|Firefox|Safari)",
  "source": "string (SEO|Ads|Direct)",
  "sex": "string (M|F)",
  "age": "integer (18-120)"
}
```

### Prediction Schema (Output)

```json
{
  "user_id": "integer",
  "purchase_time": "ISO 8601 datetime",
  "fraud_probability": "float (0.0-1.0)",
  "fraud_prediction": "integer (0|1)",
  "risk_level": "string (Low|Medium|High)",
  "processed_at": "ISO 8601 datetime",
  "model_version": "string"
}
```

---

## Infrastructure

### Local Development (Docker Compose)

**Services**:
```yaml
- mlflow: Port 5000 (experiment tracking)
- postgres: Backend for Airflow
- airflow-webserver: Port 8080 (DAG UI)
- airflow-scheduler: DAG execution
- zookeeper: Kafka coordination
- kafka: Port 9092 (message broker)
```

**Start Command**:
```bash
cd docker
docker-compose -f docker-compose-mlflow.yml up -d  # MLflow
docker-compose -f docker-compose-airflow.yml up -d # Airflow
docker-compose -f docker-compose-kafka.yml up -d   # Kafka
```

### Production Deployment (Kubernetes)

**Recommended Setup**:
- **Model Serving**: Kubernetes pods with horizontal autoscaling
- **MLflow**: Managed PostgreSQL backend, S3 artifact store
- **Airflow**: Kubernetes Executor for scalable task execution
- **Kafka**: Managed Kafka (Confluent Cloud, AWS MSK)

---

## Security & Compliance

### Data Protection

- **PII Handling**: User IDs hashed, no raw personal data in logs
- **Encryption**: TLS for Kafka, encrypted S3 buckets
- **Access Control**: RBAC for MLflow, Airflow

### Model Explainability

- **SHAP Values**: Feature importance for each prediction
- **Audit Trail**: All predictions logged with model version
- **Human Review**: High-risk transactions escalated for manual validation

---

## Monitoring & Alerting

### System Health Metrics

| Metric | Threshold | Action |
|--------|-----------|--------|
| Model AUC | < 0.70 | Alert data science team |
| Inference Latency | > 200ms (p95) | Scale infrastructure |
| Kafka Lag | > 10,000 msgs | Increase consumer parallelism |
| Airflow DAG Failure | Any | Page on-call engineer |

### MLflow Monitoring

- **Weekly**: Compare new model AUC to production baseline
- **Daily**: Check for data drift (feature distributions)
- **Per-run**: Track precision/recall at optimal threshold

---

## Disaster Recovery

**Backup Strategy**:
- **Models**: Artifact store backed up daily to S3
- **MLflow Metadata**: PostgreSQL daily snapshot
- **Airflow State**: DAG definitions in Git, metadata in PostgreSQL

**Recovery Plan**:
1. Restore latest Production model from backup
2. Redeploy using infrastructure-as-code (Terraform)
3. Resume Kafka consumers from last committed offset
4. Rerun failed Airflow DAGs

---

## Performance Characteristics

| Operation | Latency | Throughput |
|-----------|---------|------------|
| Batch Inference (10K txns) | < 5 min | 2K txns/min |
| Streaming Inference | < 100ms (p95) | 1K+ events/sec |
| Model Training | ~15 min (150K samples) | N/A |
| Feature Engineering | ~30 sec (100K rows) | 3K rows/sec |

---

## Conclusion

This architecture provides:

✅ **Scalability**: Handle millions of transactions  
✅ **Reliability**: Redundancy, fallbacks, monitoring  
✅ **Maintainability**: Modular design, clear interfaces  
✅ **Observability**: MLflow tracking, comprehensive logging  
✅ **Flexibility**: Batch + streaming modes for diverse use cases

**Next Steps**: Deploy to staging, run shadow mode, validate performance before production rollout.
