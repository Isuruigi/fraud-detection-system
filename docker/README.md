# MLflow Server

This directory contains Docker Compose configuration for running the MLflow tracking server.

## Starting MLflow Server

```powershell
# Start MLflow server
cd docker
docker-compose -f docker-compose-mlflow.yml up -d

# Check status
docker-compose -f docker-compose-mlflow.yml ps

# View logs
docker-compose -f docker-compose-mlflow.yml logs -f mlflow
```

## Accessing MLflow UI

Once started, access the MLflow UI at:
- **URL:** http://localhost:5000
- **Experiments:** View all experiments and runs
- **Models:** Access model registry

## Stopping MLflow Server

```powershell
cd docker
docker-compose -f docker-compose-mlflow.yml down
```

## Using MLflow in Python

```python
from src.utils.mlflow_utils import setup_mlflow

# Configure tracking
setup_mlflow(
    tracking_uri="http://localhost:5000",
    experiment_name="fraud-detection"
)

# MLflow will now track all runs to the server
```

## Storage

- **Tracking Data:** `../mlruns/` (experiments, runs, metrics)
- **Artifacts:** `../artifacts/` (models, plots, files)

Both directories are persisted on the host machine.
