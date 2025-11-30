"""
Fraud Detection Model Implementation

Supports multiple algorithms with cost-sensitive learning and threshold optimization.

Author: Fraud Detection Team
Date: 2025-11-30
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve
)
import xgboost as xgb
import lightgbm as lgb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDetectionModel:
    """
    Fraud detection model with support for multiple algorithms.
    
    Supports:
    - Logistic Regression
    - XGBoost
    - LightGBM
    
    Features:
    - Cost-sensitive learning
    - Threshold optimization
    - Probability calibration
    """
    
    def __init__(
        self,
        model_type: str = 'xgboost',
        cost_fp: float = 5.0,
        cost_fn: float = 100.0,
        random_state: int = 42
    ):
        """
        Initialize fraud detection model.
        
        Args:
            model_type: 'logistic', 'xgboost', or 'lightgbm'
            cost_fp: Cost of false positive
            cost_fn: Cost of false negative
            random_state: Random seed
        """
        self.model_type = model_type
        self.cost_fp = cost_fp
        self.cost_fn = cost_fn
        self.random_state = random_state
        self.model = None
        self.optimal_threshold = 0.5
        self.feature_names = None
        
        logger.info(f"Initialized {model_type} model (FP_cost={cost_fp}, FN_cost={cost_fn})")
    
    def _create_model(self, hyperparams: Optional[Dict] = None):
        """Create model instance based on type."""
        if hyperparams is None:
            hyperparams = {}
        
        if self.model_type == 'logistic':
            # Calculate class weight from costs
            fraud_weight = self.cost_fn / self.cost_fp
            class_weight = {0: 1.0, 1: fraud_weight}
            
            self.model = LogisticRegression(
                class_weight=class_weight,
                random_state=self.random_state,
                max_iter=1000,
                **hyperparams
            )
            
        elif self.model_type == 'xgboost':
            # XGBoost scale_pos_weight
            scale_pos_weight = self.cost_fn / self.cost_fp
            
            default_params = {
                'scale_pos_weight': scale_pos_weight,
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'random_state': self.random_state
            }
            default_params.update(hyperparams)
            
            self.model = xgb.XGBClassifier(**default_params)
            
        elif self.model_type == 'lightgbm':
            # LightGBM scale_pos_weight
            scale_pos_weight = self.cost_fn / self.cost_fp
            
            default_params = {
                'scale_pos_weight': scale_pos_weight,
                'objective': 'binary',
                'metric': 'auc',
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'random_state': self.random_state,
                'verbose': -1
            }
            default_params.update(hyperparams)
            
            self.model = lgb.LGBMClassifier(**default_params)
            
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        hyperparams: Optional[Dict] = None,
        optimize_threshold: bool = True
    ) -> 'FraudDetectionModel':
        """
        Train the fraud detection model.
        
        Args:
            X: Feature matrix
            y: Target variable
            hyperparams: Model hyperparameters
            optimize_threshold: Whether to optimize decision threshold
            
        Returns:
            self
        """
        logger.info(f"Training {self.model_type} on {len(X)} samples...")
        
        # Store feature names
        self.feature_names = list(X.columns)
        
        # Create and train model
        self._create_model(hyperparams)
        self.model.fit(X, y)
        
        # Optimize threshold if requested
        if optimize_threshold:
            y_proba = self.model.predict_proba(X)[:, 1]
            self.optimal_threshold = self._optimize_threshold(y, y_proba)
            logger.info(f"Optimal threshold: {self.optimal_threshold:.4f}")
        
        logger.info("✓ Training complete")
        return self
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict fraud probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of fraud probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        return self.model.predict_proba(X)[:, 1]
    
    def predict(self, X: pd.DataFrame, threshold: Optional[float] = None) -> np.ndarray:
        """
        Predict fraud labels.
        
        Args:
            X: Feature matrix
            threshold: Decision threshold (uses optimal if None)
            
        Returns:
            Array of predictions (0 or 1)
        """
        if threshold is None:
            threshold = self.optimal_threshold
        
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    def _optimize_threshold(self, y_true: np.ndarray, y_proba: np.ndarray) -> float:
        """
        Find optimal threshold that minimizes expected cost.
        
        Cost = FP * cost_fp + FN * cost_fn
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            
        Returns:
            Optimal threshold
        """
        thresholds = np.linspace(0, 1, 101)
        costs = []
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            
            cost = fp * self.cost_fp + fn * self.cost_fn
            costs.append(cost)
        
        optimal_idx = np.argmin(costs)
        return thresholds[optimal_idx]
    
    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        threshold: Optional[float] = None
    ) -> Dict:
        """
        Evaluate model performance.
        
        Args:
            X: Feature matrix
            y: True labels
            threshold: Decision threshold
            
        Returns:
            Dictionary of metrics
        """
        if threshold is None:
            threshold = self.optimal_threshold
        
        y_proba = self.predict_proba(X)
        y_pred = (y_proba >= threshold).astype(int)
        
        # Calculate metrics
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
        
        metrics = {
            'auc': roc_auc_score(y, y_proba),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'threshold': threshold,
            'tp': int(tp),
            'fp': int(fp),
            'tn': int(tn),
            'fn': int(fn),
            'total_cost': float(fp * self.cost_fp + fn * self.cost_fn)
        }
        
        return metrics
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance scores.
        
        Returns:
            DataFrame with feature names and importance scores
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        if self.model_type == 'logistic':
            importance = np.abs(self.model.coef_[0])
        elif self.model_type in ['xgboost', 'lightgbm']:
            importance = self.model.feature_importances_
        else:
            raise ValueError(f"Feature importance not supported for {self.model_type}")
        
        df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return df
    
    def save(self, path: str) -> None:
        """
        Save model to disk.
        
        Args:
            path: File path to save model
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            'model': self.model,
            'model_type': self.model_type,
            'optimal_threshold': self.optimal_threshold,
            'feature_names': self.feature_names,
            'cost_fp': self.cost_fp,
            'cost_fn': self.cost_fn,
            'random_state': self.random_state
        }
        
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        
        logger.info(f"Model saved to: {path}")
    
    @classmethod
    def load(cls, path: str) -> 'FraudDetectionModel':
        """
        Load model from disk.
        
        Args:
            path: File path to load model from
            
        Returns:
            FraudDetectionModel instance
        """
        with open(path, 'rb') as f:
            state = pickle.load(f)
        
        model = cls(
            model_type=state['model_type'],
            cost_fp=state['cost_fp'],
            cost_fn=state['cost_fn'],
            random_state=state['random_state']
        )
        
        model.model = state['model']
        model.optimal_threshold = state['optimal_threshold']
        model.feature_names = state['feature_names']
        
        logger.info(f"Model loaded from: {path}")
        return model


if __name__ == "__main__":
    # Quick test
    from sklearn.datasets import make_classification
    
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        weights=[0.9, 0.1],
        random_state=42
    )
    X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    y = pd.Series(y)
    
    # Test XGBoost
    model = FraudDetectionModel(model_type='xgboost', cost_fp=5, cost_fn=100)
    model.fit(X, y)
    
    metrics = model.evaluate(X, y)
    print("\nMetrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    
    print("\nTop 5 features:")
    print(model.get_feature_importance().head())
