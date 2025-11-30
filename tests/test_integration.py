"""
Integration Tests for Fraud Detection System

Tests end-to-end pipeline from data to predictions.

Author: Fraud Detection Team
Date: 2025-11-30
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.engineer import FeatureEngineer
from src.models.fraud_model import FraudDetectionModel


def test_end_to_end_pipeline():
    """Test complete pipeline from raw data to predictions."""
    
    print("\n" + "="*60)
    print("RUNNING END-TO-END PIPELINE TEST")
    print("="*60)
    
    # 1. Create synthetic data
    print("\n[Step 1/5] Creating synthetic data...")
    n_samples = 500
    np.random.seed(42)
    
    base_time = pd.Timestamp('2024-01-01')
    df = pd.DataFrame({
        'user_id': range(n_samples),
        'signup_time': [base_time + pd.Timedelta(hours=i) for i in range(n_samples)],
        'purchase_time': [base_time + pd.Timedelta(hours=i, minutes=30) for i in range(n_samples)],
        'purchase_value': np.random.uniform(10, 500, n_samples),
        'device_id': [f'device_{np.random.randint(1, 50)}' for _ in range(n_samples)],
        'ip_address': [f'192.168.1.{np.random.randint(1, 100)}' for _ in range(n_samples)],
        'browser': np.random.choice(['Chrome', 'Firefox', 'Safari'], n_samples),
        'source': np.random.choice(['SEO', 'Ads', 'Direct'], n_samples),
        'sex': np.random.choice(['M', 'F'], n_samples),
        'age': np.random.randint(18, 80, n_samples),
        'class': np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    })
    print(f"  ✓ Created {len(df)} samples with {df['class'].mean()*100:.1f}% fraud")
    
    # 2. Engineer features
    print("\n[Step 2/5] Engineering features...")
    engineer = FeatureEngineer(random_seed=42)
    df_featured = engineer.create_temporal_features(df)
    df_featured = engineer.create_amount_features(df_featured)
    df_featured = engineer.target_encode_categories(df_featured)
    
    feature_names = engineer.get_feature_names()
    print(f"  ✓ Created {len(feature_names)} features")
    
    # 3. Prepare training data
    print("\n[Step 3/5] Preparing training data...")
    exclude_cols = [
        'class', 'user_id', 'signup_time', 'purchase_time',
        'device_id', 'ip_address', 'browser', 'source', 'sex',
        'account_age_category'
    ]
    feature_cols = [c for c in df_featured.columns if c not in exclude_cols and c in feature_names]
    
    X = df_featured[feature_cols].fillna(0)
    y = df_featured['class']
    print(f"  ✓ Prepared {len(feature_cols)} features for training")
    
    # 4. Train model
    print("\n[Step 4/5] Training model...")
    model = FraudDetectionModel(model_type='logistic', cost_fp=5, cost_fn=100, random_state=42)
    model.fit(X, y, optimize_threshold=True)
    print(f"  ✓ Model trained (threshold={model.optimal_threshold:.3f})")
    
    # 5. Make predictions
    print("\n[Step 5/5] Making predictions...")
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    print(f"  ✓ Generated {len(predictions)} predictions")
    
    # 6. Verify
    print("\n[Verification]")
    assert len(predictions) == n_samples, "Prediction count mismatch"
    assert set(predictions).issubset({0, 1}), "Predictions not binary"
    assert (probabilities >= 0).all() and (probabilities <= 1).all(), "Probabilities out of range"
    
    # Calculate metrics
    from sklearn.metrics import roc_auc_score, precision_score, recall_score
    auc = roc_auc_score(y, probabilities)
    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    
    print(f"  ✓ AUC: {auc:.3f}")
    print(f"  ✓ Precision: {precision:.3f}")
    print(f"  ✓ Recall: {recall:.3f}")
    
    print("\n" + "="*60)
    print("✅ END-TO-END PIPELINE TEST PASSED")
    print("="*60)
    
    assert auc > 0.5, "Model should perform better than random"


def test_feature_pipeline_deterministic():
    """Feature engineering should be deterministic."""
    
    print("\n" + "="*60)
    print("TESTING FEATURE PIPELINE DETERMINISM")
    print("="*60)
    
    # Create data
    n_samples = 100
    np.random.seed(42)
    base_time = pd.Timestamp('2024-01-01')
    
    df = pd.DataFrame({
        'user_id': range(n_samples),
        'signup_time': [base_time + pd.Timedelta(hours=i) for i in range(n_samples)],
        'purchase_time': [base_time + pd.Timedelta(hours=i, minutes=30) for i in range(n_samples)],
        'purchase_value': np.random.uniform(10, 500, n_samples),
        'device_id': [f'device_{np.random.randint(1, 20)}' for _ in range(n_samples)],
        'ip_address': [f'192.168.1.{np.random.randint(1, 30)}' for _ in range(n_samples)],
        'browser': np.random.choice(['Chrome', 'Firefox'], n_samples),
        'source': np.random.choice(['SEO', 'Ads'], n_samples),
        'sex': np.random.choice(['M', 'F'], n_samples),
        'age': np.random.randint(18, 80, n_samples),
        'class': np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    })
    
    # Run feature engineering twice
    print("\n[Pass 1] Running feature engineering...")
    engineer1 = FeatureEngineer(random_seed=42)
    df1 = engineer1.create_temporal_features(df.copy())
    df1 = engineer1.create_amount_features(df1)
    df1 = engineer1.target_encode_categories(df1)
    
    print("[Pass 2] Running feature engineering...")
    engineer2 = FeatureEngineer(random_seed=42)
    df2 = engineer2.create_temporal_features(df.copy())
    df2 = engineer2.create_amount_features(df2)
    df2 = engineer2.target_encode_categories(df2)
    
    # Compare all features
    print("\n[Verification] Comparing features...")
    feature_cols = engineer1.get_feature_names()
    mismatches = []
    
    for col in feature_cols:
        if col == 'account_age_category':  # Skip categorical
            continue
        
        if not (df1[col].equals(df2[col]) or np.allclose(df1[col].fillna(0), df2[col].fillna(0), rtol=1e-5)):
            mismatches.append(col)
    
    if mismatches:
        print(f"  ✗ Mismatched features: {mismatches}")
        assert False, f"Features not deterministic: {mismatches}"
    
    print(f"  ✓ All {len(feature_cols)} features are deterministic")
    print("\n✅ FEATURE PIPELINE DETERMINISM TEST PASSED")


def test_model_reproducibility():
    """Model training should be reproducible with same seed."""
    
    print("\n" + "="*60)
    print("TESTING MODEL REPRODUCIBILITY")
    print("="*60)
    
    # Create data
    n_samples = 200
    np.random.seed(42)
    base_time = pd.Timestamp('2024-01-01')
    
    df = pd.DataFrame({
        'user_id': range(n_samples),
        'signup_time': [base_time + pd.Timedelta(hours=i) for i in range(n_samples)],
        'purchase_time': [base_time + pd.Timedelta(hours=i, minutes=30) for i in range(n_samples)],
        'purchase_value': np.random.uniform(10, 500, n_samples),
        'device_id': [f'device_{np.random.randint(1, 20)}' for _ in range(n_samples)],
        'ip_address': [f'192.168.1.{np.random.randint(1, 30)}' for _ in range(n_samples)],
        'browser': np.random.choice(['Chrome', 'Firefox'], n_samples),
        'source': np.random.choice(['SEO', 'Ads'], n_samples),
        'sex': np.random.choice(['M', 'F'], n_samples),
        'age': np.random.randint(18, 80, n_samples),
        'class': np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    })
    
    # Engineer features
    print("\n[Preparation] Engineering features...")
    engineer = FeatureEngineer(random_seed=42)
    df_featured = engineer.create_temporal_features(df)
    df_featured = engineer.create_amount_features(df_featured)
    df_featured = engineer.target_encode_categories(df_featured)
    
    feature_cols = [c for c in engineer.get_feature_names() if c != 'account_age_category']
    X = df_featured[feature_cols].fillna(0)
    y = df_featured['class']
    
    # Train model twice with same seed
    print("[Pass 1] Training model with seed=42...")
    model1 = FraudDetectionModel(model_type='logistic', random_state=42)
    model1.fit(X, y, optimize_threshold=False)
    pred1 = model1.predict_proba(X)
    
    print("[Pass 2] Training model with seed=42...")
    model2 = FraudDetectionModel(model_type='logistic', random_state=42)
    model2.fit(X, y, optimize_threshold=False)
    pred2 = model2.predict_proba(X)
    
    # Predictions should match
    print("\n[Verification] Comparing predictions...")
    assert np.allclose(pred1, pred2, rtol=1e-5), "Predictions not reproducible"
    
    max_diff = np.abs(pred1 - pred2).max()
    print(f"  ✓ Max prediction difference: {max_diff:.2e}")
    print(f"  ✓ Predictions are identical")
    
    print("\n✅ MODEL REPRODUCIBILITY TEST PASSED")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
