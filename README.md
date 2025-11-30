# Fraud Detection System

A comprehensive machine learning system for detecting fraudulent transactions using advanced feature engineering, real-time streaming, and MLOps best practices.

## 🎯 Project Overview

This system implements a production-ready fraud detection pipeline with:
- Real-time transaction processing
- Advanced feature engineering
- Multiple ML models (XGBoost, LightGBM, Neural Networks)
- MLflow experiment tracking
- Apache Airflow orchestration
- Docker containerization
- Comprehensive monitoring and alerting

## 📋 Prerequisites

- **Python**: 3.9 or 3.10
- **Git**: Latest version
- **Docker**: Latest version
- **Docker Compose**: v2.0+
- **Make**: (Optional, for Windows use alternative commands)

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/Isuruigi/fraud-detection-system.git
cd fraud-detection-system
```

### 2. Set Up Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment Variables
```bash
# Copy example env file
cp .env.example .env

# Edit .env with your configurations
```

### 4. Run with Docker
```bash
docker-compose up -d
```

## 📁 Project Structure

```
fraud-detection-system/
├── data/                    # Data storage
│   ├── raw/                # Raw transaction data
│   ├── processed/          # Processed features
│   └── schema/             # Data schemas
├── src/                    # Source code
│   ├── data_pipeline/      # ETL pipelines
│   ├── features/           # Feature engineering
│   ├── models/             # ML models
│   ├── streaming/          # Real-time processing
│   └── utils/              # Utilities
├── tests/                  # Unit and integration tests
├── notebooks/              # Jupyter notebooks for EDA
├── docs/                   # Documentation
├── airflow/                # Airflow DAGs and configs
├── docker/                 # Docker configurations
├── artifacts/              # Model artifacts and evaluations
│   ├── models/            # Saved models
│   ├── evaluation/        # Evaluation reports
│   └── shap/              # SHAP explanations
├── mlruns/                # MLflow tracking
└── analytics/             # Analytics dashboards

```

## 🛠️ Development

### Running Tests
```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_features.py

# Run with coverage
pytest --cov=src tests/
```

### Training Models
```bash
python src/models/train.py --config config/model_config.yaml
```

### Starting Airflow
```bash
cd airflow
airflow webserver --port 8080
airflow scheduler
```

## 📊 Features

- **Data Pipeline**: Automated ETL with Apache Airflow
- **Feature Engineering**: Advanced transaction features
- **Model Training**: Multiple algorithms with hyperparameter tuning
- **Real-time Scoring**: Streaming prediction service
- **Monitoring**: MLflow tracking and model performance monitoring
- **Explainability**: SHAP values for model interpretability

## 🔒 Security

- All sensitive data encrypted at rest
- API authentication required
- Rate limiting implemented
- Regular security audits

## 📝 License
All rights reserved


## 👥 Contributors



## 📧 Contact


