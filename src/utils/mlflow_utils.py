"""
MLflow Utilities for Fraud Detection System

Handles experiment tracking, model logging, and model registry.

Author: Fraud Detection Team
Date: 2025-11-30
"""

import logging
from typing import Dict, List, Optional
from datetime import datetime

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_mlflow(
    tracking_uri: str = "http://localhost:5000",
    experiment_name: str = "fraud-detection"
) -> None:
    """
    Initialize MLflow tracking.
    
    Args:
        tracking_uri: MLflow tracking server URI
        experiment_name: Name of experiment
    """
    logger.info(f"Setting up MLflow tracking...")
    
    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        
        logger.info(f"✓ MLflow configured: {tracking_uri}")
        logger.info(f"✓ Experiment: {experiment_name}")
        
    except Exception as e:
        logger.warning(f"MLflow setup failed: {e}")
        logger.warning("Continuing without MLflow tracking...")


def log_preprocessing_run(
    data_version: str,
    feature_count: int,
    preprocessing_params: Dict,
    quality_metrics: Dict
) -> Optional[str]:
    """
    Log data preprocessing run to MLflow.
    
    Args:
        data_version: Version identifier for data
        feature_count: Number of features created
        preprocessing_params: Preprocessing parameters
        quality_metrics: Data quality metrics
        
    Returns:
        MLflow run ID (or None if MLflow not available)
    """
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"preprocessing_{timestamp}"
        
        with mlflow.start_run(run_name=run_name) as run:
            # Log parameters
            mlflow.log_param("data_version", data_version)
            mlflow.log_param("feature_count", feature_count)
            
            for key, value in preprocessing_params.items():
                mlflow.log_param(key, value)
            
            # Log metrics
            if 'fraud_ratio' in quality_metrics:
                mlflow.log_metric("fraud_ratio", quality_metrics['fraud_ratio'])
            if 'missing_values_pct' in quality_metrics:
                mlflow.log_metric("missing_values_pct", quality_metrics['missing_values_pct'])
            if 'duplicate_count' in quality_metrics:
                mlflow.log_metric("duplicate_count", quality_metrics['duplicate_count'])
            
            # Log tags
            mlflow.set_tag("stage", "preprocessing")
            
            logger.info(f"✓ Logged preprocessing run: {run.info.run_id}")
            return run.info.run_id
    
    except Exception as e:
        logger.warning(f"MLflow logging failed: {e}")
        return None


def log_training_run(
    model_type: str,
    hyperparameters: Dict,
    cv_results: Dict,
    test_metrics: Dict,
    model,
    X_test: pd.DataFrame,
    feature_names: List[str],
    cost_fp: float = 5.0,
    cost_fn: float = 100.0
) -> Optional[str]:
    """
    Log model training run to MLflow.
    
    Args:
        model_type: Type of model (logistic, xgboost, lightgbm)
        hyperparameters: Model hyperparameters
        cv_results: Cross-validation results
        test_metrics: Test set metrics
        model: Trained model object
        X_test: Test features for signature
        feature_names: List of feature names
        cost_fp: False positive cost
        cost_fn: False negative cost
        
    Returns:
        MLflow run ID (or None if MLflow not available)
    """
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{model_type}_{timestamp}"
        
        with mlflow.start_run(run_name=run_name) as run:
            # Log parameters
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("cost_fp", cost_fp)
            mlflow.log_param("cost_fn", cost_fn)
            
            if hyperparameters:
                for key, value in hyperparameters.items():
                    mlflow.log_param(key, value)
            
            # Log CV metrics
            for key, value in cv_results.items():
                mlflow.log_metric(key, value)
            
            # Log test metrics
            for key, value in test_metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"test_{key}", value)
            
            # Log model
            if hasattr(model, 'model'):  # FraudDetectionModel wrapper
                actual_model = model.model
            else:
                actual_model = model
            
            # Infer signature
            from mlflow.models.signature import infer_signature
            signature = infer_signature(X_test, model.predict_proba(X_test))
            
            # Log based on model type
            if model_type == 'logistic':
                mlflow.sklearn.log_model(
                    actual_model,
                    "model",
                    signature=signature,
                    input_example=X_test.head(5)
                )
            elif model_type == 'xgboost':
                mlflow.xgboost.log_model(
                    actual_model,
                    "model",
                    signature=signature,
                    input_example=X_test.head(5)
                )
            elif model_type == 'lightgbm':
                mlflow.lightgbm.log_model(
                    actual_model,
                    "model",
                    signature=signature,
                    input_example=X_test.head(5)
                )
            
            # Set tags
            mlflow.set_tag("model_type", model_type)
            mlflow.set_tag("stage", "training")
            
            # Mark production-ready if metrics are good
            is_production_ready = (
                test_metrics.get('auc', 0) > 0.75 and
                test_metrics.get('recall', 0) > 0.5
            )
            mlflow.set_tag("production_ready", str(is_production_ready))
            
            logger.info(f"✓ Logged training run: {run.info.run_id}")
            logger.info(f"  Production ready: {is_production_ready}")
            
            return run.info.run_id
    
    except Exception as e:
        logger.warning(f"MLflow logging failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def load_production_model(experiment_name: str = "fraud-detection"):
    """
    Load best production model from MLflow.
    
    Args:
        experiment_name: Name of experiment
        
    Returns:
        Loaded model
    """
    try:
        # Get experiment
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            logger.error(f"Experiment '{experiment_name}' not found")
            return None
        
        # Search for production-ready runs
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="tags.production_ready = 'True'",
            order_by=["metrics.test_auc DESC"],
            max_results=1
        )
        
        if runs.empty:
            logger.error("No production-ready models found")
            return None
        
        run_id = runs.iloc[0]['run_id']
        
        # Load model
        model_uri = f"runs:/{run_id}/model"
        model = mlflow.pyfunc.load_model(model_uri)
        
        logger.info(f"✓ Loaded production model from run: {run_id}")
        
        return model
    
    except Exception as e:
        logger.error(f"Failed to load production model: {e}")
        return None


def register_model(
    run_id: str,
    model_name: str = "fraud-detector",
    stage: str = "Staging"
) -> None:
    """
    Register model to MLflow Model Registry.
    
    Args:
        run_id: MLflow run ID
        model_name: Name for registered model
        stage: Stage to transition to (Staging/Production)
    """
    try:
        # Register model
        model_uri = f"runs:/{run_id}/model"
        
        result = mlflow.register_model(model_uri, model_name)
        
        # Transition to stage
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        
        client.transition_model_version_stage(
            name=model_name,
            version=result.version,
            stage=stage
        )
        
        logger.info(f"✓ Model registered: {model_name} v{result.version}")
        logger.info(f"✓ Transitioned to: {stage}")
        
    except Exception as e:
        logger.error(f"Model registration failed: {e}")


def promote_best_model(
    experiment_name: str,
    metric: str = "test_auc",
    model_name: str = "fraud-detector"
) -> None:
    """
    Promote best model to Production stage.
    
    Args:
        experiment_name: Name of experiment
        metric: Metric to optimize
        model_name: Name of registered model
    """
    try:
        # Get experiment
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            logger.error(f"Experiment '{experiment_name}' not found")
            return
        
        # Find best run
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=[f"metrics.{metric} DESC"],
            max_results=1
        )
        
        if runs.empty:
            logger.error("No runs found")
            return
        
        best_run_id = runs.iloc[0]['run_id']
        best_metric = runs.iloc[0][f'metrics.{metric}']
        
        logger.info(f"Best run: {best_run_id} ({metric}={best_metric:.4f})")
        
        # Register and promote
        register_model(best_run_id, model_name, stage="Production")
        
        logger.info(f"✓ Promoted model to Production")
        
    except Exception as e:
        logger.error(f"Model promotion failed: {e}")


def log_artifacts(artifact_paths: List[str]) -> None:
    """
    Log artifact files to current MLflow run.
    
    Args:
        artifact_paths: List of file paths to log
    """
    try:
        for path in artifact_paths:
            mlflow.log_artifact(path)
            logger.info(f"✓ Logged artifact: {path}")
    except Exception as e:
        logger.warning(f"Artifact logging failed: {e}")


if __name__ == "__main__":
    # Test MLflow setup
    setup_mlflow(tracking_uri="./mlruns", experiment_name="test-experiment")
    
    # Test preprocessing logging
    run_id = log_preprocessing_run(
        data_version="v1",
        feature_count=26,
        preprocessing_params={"raw_data_path": "data/raw/Fraud_Data.csv"},
        quality_metrics={"fraud_ratio": 0.1025, "missing_values_pct": 0.0}
    )
    
    print(f"\nPreprocessing run ID: {run_id}")
