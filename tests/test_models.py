"""
Comprehensive Test Suite for Fraud Detection Models

Tests model training, threshold optimization, predictions, and persistence.

Author: Fraud Detection Team
Date: 2025-11-30
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.fraud_model import FraudDetectionModel


@pytest.fixture
def sample_train_data():
    """Create synthetic training data."""
    np.random.seed(42)
    n_samples = 1000
    n_features = 10
    
    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f'feature_{i}' for i in range(n_features)]
    )
    y = pd.Series(np.random.choice([0, 1], n_samples, p=[0.9, 0.1]))
    
    return X, y


@pytest.fixture
def trained_logistic_model(sample_train_data):
    """Create trained logistic model for testing."""
    X, y = sample_train_data
    model = FraudDetectionModel(model_type='logistic', cost_fp=5, cost_fn=100)
    model.fit(X, y)
    return model


@pytest.fixture
def trained_xgboost_model(sample_train_data):
    """Create trained XGBoost model for testing."""
    X, y = sample_train_data
    model = FraudDetectionModel(model_type='xgboost', cost_fp=5, cost_fn=100)
    model.fit(X, y)
    return model


class TestModelTraining:
    """Test model training functionality."""
    
    def test_logistic_trains_without_error(self, sample_train_data):
        """Logistic regression should train successfully."""
        X, y = sample_train_data
        model = FraudDetectionModel(model_type='logistic')
        model.fit(X, y)
        
        assert model.model is not None
        assert model.feature_names is not None
    
    def test_xgboost_trains_without_error(self, sample_train_data):
        """XGBoost should train successfully."""
        X, y = sample_train_data
        model = FraudDetectionModel(model_type='xgboost')
        model.fit(X, y)
        
        assert model.model is not None
        assert model.feature_names is not None
    
    def test_lightgbm_trains_without_error(self, sample_train_data):
        """LightGBM should train successfully."""
        X, y = sample_train_data
        model = FraudDetectionModel(model_type='lightgbm')
        model.fit(X, y)
        
        assert model.model is not None
        assert model.feature_names is not None
    
    def test_model_has_required_attributes(self, trained_logistic_model):
        """Model should have required attributes after training."""
        assert hasattr(trained_logistic_model, 'model')
        assert hasattr(trained_logistic_model, 'feature_names')
        assert hasattr(trained_logistic_model, 'optimal_threshold')
        assert len(trained_logistic_model.feature_names) > 0
    
    def test_feature_names_stored_correctly(self, sample_train_data):
        """Feature names should match input DataFrame columns."""
        X, y = sample_train_data
        model = FraudDetectionModel(model_type='logistic')
        model.fit(X, y)
        
        assert model.feature_names == list(X.columns)


class TestThresholdOptimization:
    """Test threshold optimization functionality."""
    
    def test_optimal_threshold_in_valid_range(self, trained_logistic_model):
        """Optimal threshold should be between 0 and 1."""
        assert 0 < trained_logistic_model.optimal_threshold < 1
    
    def test_threshold_optimization_reduces_cost(self, sample_train_data):
        """Optimized threshold should have lower cost than default 0.5."""
        X, y = sample_train_data
        
        # Train model with threshold optimization
        model_optimized = FraudDetectionModel(model_type='logistic', cost_fp=5, cost_fn=100)
        model_optimized.fit(X, y, optimize_threshold=True)
        
        # Evaluate with optimized threshold
        metrics_optimized = model_optimized.evaluate(X, y)
        
        # Evaluate with default threshold 0.5
        metrics_default = model_optimized.evaluate(X, y, threshold=0.5)
        
        # Optimized should have lower or equal cost
        assert metrics_optimized['total_cost'] <= metrics_default['total_cost']
    
    def test_cost_calculation_correct(self, trained_logistic_model, sample_train_data):
        """Total cost should equal FP*cost_fp + FN*cost_fn."""
        X, y = sample_train_data
        metrics = trained_logistic_model.evaluate(X, y)
        
        expected_cost = metrics['fp'] * 5 + metrics['fn'] * 100
        assert abs(metrics['total_cost'] - expected_cost) < 0.01
    
    def test_different_costs_give_different_thresholds(self, sample_train_data):
        """Different cost ratios should produce different optimal thresholds."""
        X, y = sample_train_data
        
        # High FN cost should lead to lower threshold (more sensitive)
        model_high_fn = FraudDetectionModel(model_type='logistic', cost_fp=5, cost_fn=100)
        model_high_fn.fit(X, y)
        
        # Equal costs should lead to threshold closer to 0.5
        model_equal = FraudDetectionModel(model_type='logistic', cost_fp=50, cost_fn=50)
        model_equal.fit(X, y)
        
        # These should be different (though exact relationship depends on data)
        assert model_high_fn.optimal_threshold != model_equal.optimal_threshold


class TestModelPredictions:
    """Test model prediction functionality."""
    
    def test_predict_proba_returns_probabilities(self, trained_logistic_model, sample_train_data):
        """predict_proba should return values between 0 and 1."""
        X, _ = sample_train_data
        proba = trained_logistic_model.predict_proba(X)
        
        assert (proba >= 0).all(), "Probabilities should be >= 0"
        assert (proba <= 1).all(), "Probabilities should be <= 1"
        assert len(proba) == len(X), "Should predict for all samples"
    
    def test_predict_returns_binary(self, trained_logistic_model, sample_train_data):
        """predict should return binary predictions."""
        X, _ = sample_train_data
        pred = trained_logistic_model.predict(X, threshold=0.5)
        
        assert set(pred).issubset({0, 1}), "Predictions should be binary"
        assert len(pred) == len(X), "Should predict for all samples"
    
    def test_predictions_consistent(self, trained_logistic_model, sample_train_data):
        """Multiple predictions on same data should be identical."""
        X, _ = sample_train_data
        pred1 = trained_logistic_model.predict_proba(X)
        pred2 = trained_logistic_model.predict_proba(X)
        
        assert np.allclose(pred1, pred2), "Predictions should be deterministic"
    
    def test_threshold_affects_predictions(self, trained_logistic_model, sample_train_data):
        """Different thresholds should produce different predictions."""
        X, _ = sample_train_data
        
        pred_low = trained_logistic_model.predict(X, threshold=0.1)
        pred_high = trained_logistic_model.predict(X, threshold=0.9)
        
        # Lower threshold should predict more positives
        assert pred_low.sum() >= pred_high.sum()
    
    def test_predict_without_fit_raises_error(self, sample_train_data):
        """Predicting before training should raise error."""
        X, _ = sample_train_data
        model = FraudDetectionModel(model_type='logistic')
        
        with pytest.raises(ValueError, match="Model not trained"):
            model.predict_proba(X)


class TestModelSaveLoad:
    """Test model persistence functionality."""
    
    def test_save_and_load_model(self, trained_logistic_model, sample_train_data, tmp_path):
        """Saved model should load correctly and make same predictions."""
        X, _ = sample_train_data
        
        # Get predictions before save
        pred_before = trained_logistic_model.predict_proba(X)
        
        # Save model
        model_path = tmp_path / "test_model.pkl"
        trained_logistic_model.save(str(model_path))
        
        assert model_path.exists(), "Model file should be created"
        
        # Load model
        loaded_model = FraudDetectionModel.load(str(model_path))
        
        # Get predictions after load
        pred_after = loaded_model.predict_proba(X)
        
        # Predictions should match
        assert np.allclose(pred_before, pred_after), "Loaded model should make same predictions"
    
    def test_loaded_model_has_same_attributes(self, trained_logistic_model, tmp_path):
        """Loaded model should have same attributes as original."""
        model_path = tmp_path / "test_model.pkl"
        trained_logistic_model.save(str(model_path))
        
        loaded_model = FraudDetectionModel.load(str(model_path))
        
        assert loaded_model.model_type == trained_logistic_model.model_type
        assert loaded_model.optimal_threshold == trained_logistic_model.optimal_threshold
        assert loaded_model.feature_names == trained_logistic_model.feature_names
        assert loaded_model.cost_fp == trained_logistic_model.cost_fp
        assert loaded_model.cost_fn == trained_logistic_model.cost_fn
    
    def test_save_creates_directory(self, trained_logistic_model, tmp_path):
        """Save should create parent directories if they don't exist."""
        model_path = tmp_path / "nested" / "dir" / "model.pkl"
        
        trained_logistic_model.save(str(model_path))
        
        assert model_path.exists(), "Model and parent directories should be created"


class TestModelEvaluation:
    """Test model evaluation functionality."""
    
    def test_evaluate_returns_all_metrics(self, trained_logistic_model, sample_train_data):
        """Evaluate should return all expected metrics."""
        X, y = sample_train_data
        metrics = trained_logistic_model.evaluate(X, y)
        
        required_metrics = ['auc', 'precision', 'recall', 'f1', 'threshold', 'tp', 'fp', 'tn', 'fn', 'total_cost']
        
        for metric in required_metrics:
            assert metric in metrics, f"Missing metric: {metric}"
    
    def test_confusion_matrix_sums_to_total(self, trained_logistic_model, sample_train_data):
        """TP + TN + FP + FN should equal total samples."""
        X, y = sample_train_data
        metrics = trained_logistic_model.evaluate(X, y)
        
        total = metrics['tp'] + metrics['tn'] + metrics['fp'] + metrics['fn']
        assert total == len(X), "Confusion matrix should account for all samples"
    
    def test_metrics_in_valid_ranges(self, trained_logistic_model, sample_train_data):
        """Metrics should be in valid ranges."""
        X, y = sample_train_data
        metrics = trained_logistic_model.evaluate(X, y)
        
        assert 0 <= metrics['auc'] <= 1, "AUC should be between 0 and 1"
        assert 0 <= metrics['precision'] <= 1, "Precision should be between 0 and 1"
        assert 0 <= metrics['recall'] <= 1, "Recall should be between 0 and 1"
        assert 0 <= metrics['f1'] <= 1, "F1 should be between 0 and 1"
        assert metrics['total_cost'] >= 0, "Cost should be non-negative"


class TestModelPerformance:
    """Test model performance on synthetic data."""
    
    def test_model_meets_auc_threshold(self, trained_logistic_model, sample_train_data):
        """Model should achieve reasonable AUC on training data."""
        X, y = sample_train_data
        
        proba = trained_logistic_model.predict_proba(X)
        auc = roc_auc_score(y, proba)
        
        # Should be better than random (0.5) even on synthetic data
        assert auc > 0.5, f"AUC {auc:.4f} should be better than random"
    
    def test_xgboost_outperforms_logistic(self, sample_train_data):
        """XGBoost should generally perform better than logistic on complex data."""
        X, y = sample_train_data
        
        # Train both models
        logistic = FraudDetectionModel(model_type='logistic')
        xgboost = FraudDetectionModel(model_type='xgboost')
        
        logistic.fit(X, y)
        xgboost.fit(X, y)
        
        # Evaluate
        metrics_logistic = logistic.evaluate(X, y)
        metrics_xgboost = xgboost.evaluate(X, y)
        
        # XGBoost should be at least as good (on training data it's often better)
        assert metrics_xgboost['auc'] >= metrics_logistic['auc'] - 0.05


class TestFeatureImportance:
    """Test feature importance extraction."""
    
    def test_feature_importance_for_logistic(self, trained_logistic_model):
        """Logistic model should return feature importance."""
        importance_df = trained_logistic_model.get_feature_importance()
        
        assert len(importance_df) > 0, "Should return importance for features"
        assert 'feature' in importance_df.columns
        assert 'importance' in importance_df.columns
        assert all(importance_df['importance'] >= 0), "Importance should be non-negative"
    
    def test_feature_importance_for_xgboost(self, trained_xgboost_model):
        """XGBoost model should return feature importance."""
        importance_df = trained_xgboost_model.get_feature_importance()
        
        assert len(importance_df) > 0, "Should return importance for features"
        assert 'feature' in importance_df.columns
        assert 'importance' in importance_df.columns
    
    def test_feature_importance_sorted(self, trained_logistic_model):
        """Feature importance should be sorted by importance."""
        importance_df = trained_logistic_model.get_feature_importance()
        
        # Check if sorted in descending order
        importance_values = importance_df['importance'].values
        assert all(importance_values[i] >= importance_values[i+1] for i in range(len(importance_values)-1)), \
            "Feature importance should be sorted descending"


class TestModelTypes:
    """Test different model types."""
    
    @pytest.mark.parametrize("model_type", ['logistic', 'xgboost', 'lightgbm'])
    def test_all_model_types_train(self, sample_train_data, model_type):
        """All model types should train successfully."""
        X, y = sample_train_data
        model = FraudDetectionModel(model_type=model_type)
        model.fit(X, y)
        
        assert model.model is not None
        metrics = model.evaluate(X, y)
        assert metrics['auc'] > 0.5
    
    def test_invalid_model_type_raises_error(self):
        """Invalid model type should raise error."""
        with pytest.raises(ValueError, match="Unknown model_type"):
            model = FraudDetectionModel(model_type='invalid_type')
            model._create_model()


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_handles_all_same_class(self):
        """Should handle data with only one class (no fraud)."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series([0] * 100)  # All legitimate
        
        model = FraudDetectionModel(model_type='logistic')
        model.fit(X, y)
        
        # Should still make predictions
        pred = model.predict_proba(X)
        assert len(pred) == len(X)
    
    def test_handles_single_sample_prediction(self, trained_logistic_model):
        """Should handle prediction on single sample."""
        X_single = pd.DataFrame([[0.5] * 10], columns=[f'feature_{i}' for i in range(10)])
        
        pred = trained_logistic_model.predict_proba(X_single)
        assert len(pred) == 1
        assert 0 <= pred[0] <= 1


# Pytest configuration
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
