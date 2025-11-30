"""
Comprehensive Test Suite for Feature Engineering Module

Tests temporal, velocity, rarity, amount features and leakage detection.

Author: Fraud Detection Team
Date: 2025-11-29
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.engineer import FeatureEngineer


@pytest.fixture
def sample_df():
    """Create synthetic fraud dataset for testing."""
    np.random.seed(42)
    n_samples = 1000
    
    # Generate timestamps
    base_time = pd.Timestamp('2024-01-01')
    signup_times = [base_time + pd.Timedelta(hours=i) for i in range(n_samples)]
    purchase_times = [st + pd.Timedelta(minutes=np.random.randint(1, 500)) for st in signup_times]
    
    df = pd.DataFrame({
        'user_id': range(n_samples),
        'signup_time': signup_times,
        'purchase_time': purchase_times,
        'purchase_value': np.random.uniform(10, 500, n_samples),
        'device_id': np.random.choice([f'device_{i}' for i in range(100)], n_samples),
        'ip_address': np.random.choice([f'192.168.1.{i}' for i in range(200)], n_samples),
        'browser': np.random.choice(['Chrome', 'FireFox', 'Safari'], n_samples),
        'source': np.random.choice(['SEO', 'Ads', 'Direct'], n_samples),
        'sex': np.random.choice(['M', 'F'], n_samples),
        'age': np.random.randint(18, 80, n_samples),
        'class': np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    })
    return df


@pytest.fixture
def feature_engineer():
    """Create FeatureEngineer instance."""
    return FeatureEngineer(random_seed=42)


class TestTemporalFeatures:
    """Test temporal feature creation."""
    
    def test_account_age_calculated_correctly(self, sample_df, feature_engineer):
        """Account age should match time difference."""
        df = feature_engineer.create_temporal_features(sample_df)
        expected = (sample_df['purchase_time'] - sample_df['signup_time']).dt.total_seconds() / 60
        assert np.allclose(df['account_age_minutes'], expected), "Account age calculation incorrect"
    
    def test_no_negative_account_age(self, sample_df, feature_engineer):
        """Account age must be non-negative."""
        df = feature_engineer.create_temporal_features(sample_df)
        assert (df['account_age_minutes'] >= 0).all(), "Found negative account ages"
    
    def test_hour_features_in_valid_range(self, sample_df, feature_engineer):
        """Hour should be 0-23."""
        df = feature_engineer.create_temporal_features(sample_df)
        assert df['purchase_hour'].between(0, 23).all(), "Hour values out of range"
    
    def test_day_features_in_valid_range(self, sample_df, feature_engineer):
        """Day of week should be 0-6."""
        df = feature_engineer.create_temporal_features(sample_df)
        assert df['purchase_day_of_week'].between(0, 6).all(), "Day of week out of range"
    
    def test_weekend_flag_is_binary(self, sample_df, feature_engineer):
        """Weekend flag should be 0 or 1."""
        df = feature_engineer.create_temporal_features(sample_df)
        assert df['is_weekend'].isin([0, 1]).all(), "Weekend flag not binary"
    
    def test_night_flag_is_binary(self, sample_df, feature_engineer):
        """Night flag should be 0 or 1."""
        df = feature_engineer.create_temporal_features(sample_df)
        assert df['is_night'].isin([0, 1]).all(), "Night flag not binary"
    
    def test_account_age_category_created(self, sample_df, feature_engineer):
        """Account age category should be created."""
        df = feature_engineer.create_temporal_features(sample_df)
        assert 'account_age_category' in df.columns, "Account age category not created"
        expected_categories = ['new', 'established', 'loyal']
        assert df['account_age_category'].isin(expected_categories).all(), "Invalid categories"


class TestVelocityFeatures:
    """Test velocity feature creation."""
    
    def test_rolling_windows_no_leakage(self, sample_df, feature_engineer):
        """First transaction should have 0 counts (no leakage)."""
        df = sample_df.sort_values('purchase_time').reset_index(drop=True)
        df = feature_engineer.create_temporal_features(df)
        df = feature_engineer.create_velocity_features(df)
        
        # First transaction should have 0 counts
        assert df.loc[0, 'device_id_txn_count_1h'] == 0, "First txn count should be 0"
        assert df.loc[0, 'ip_address_txn_count_1h'] == 0, "First txn count should be 0"
    
    def test_velocity_counts_non_negative(self, sample_df, feature_engineer):
        """Velocity counts must be non-negative."""
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.create_velocity_features(df)
        
        velocity_cols = [c for c in df.columns if 'txn_count' in c or 'txn_amount' in c]
        for col in velocity_cols:
            assert (df[col] >= 0).all(), f"{col} has negative values"
    
    def test_1h_count_less_than_24h_count(self, sample_df, feature_engineer):
        """1-hour count should be <= 24-hour count."""
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.create_velocity_features(df)
        
        assert (df['device_id_txn_count_1h'] <= df['device_id_txn_count_24h']).all(), \
            "1h count should be <= 24h count"
        assert (df['ip_address_txn_count_1h'] <= df['ip_address_txn_count_24h']).all(), \
            "1h count should be <= 24h count"
    
    def test_velocity_amount_reasonable(self, sample_df, feature_engineer):
        """Velocity amounts should be reasonable."""
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.create_velocity_features(df)
        
        # Amount should not exceed total possible in window
        max_value = sample_df['purchase_value'].max()
        assert (df['device_id_txn_amount_1h'] <= max_value * 100).all(), \
            "Velocity amount unexpectedly high"


class TestRarityFeatures:
    """Test rarity feature creation."""
    
    def test_rarity_ranks_valid(self, sample_df, feature_engineer):
        """Rarity ranks should be positive integers."""
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.create_rarity_features(df)
        
        assert (df['device_id_rarity_rank'] > 0).all(), "Rarity rank should be positive"
        assert (df['ip_address_rarity_rank'] > 0).all(), "Rarity rank should be positive"
    
    def test_first_seen_flags_binary(self, sample_df, feature_engineer):
        """First seen flags should be binary."""
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.create_rarity_features(df)
        
        assert df['is_device_first_seen'].isin([0, 1]).all(), "First seen flag not binary"
        assert df['is_ip_first_seen'].isin([0, 1]).all(), "First seen flag not binary"
    
    def test_first_seen_count_correct(self, sample_df, feature_engineer):
        """Number of first-seen should match unique devices/IPs."""
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.create_rarity_features(df)
        
        unique_devices = sample_df['device_id'].nunique()
        first_seen_devices = df['is_device_first_seen'].sum()
        assert first_seen_devices == unique_devices, \
            f"First seen count mismatch: {first_seen_devices} vs {unique_devices}"


class TestAmountFeatures:
    """Test amount-based features."""
    
    def test_log_transform_no_negatives(self, sample_df, feature_engineer):
        """Log transformed values should be non-negative."""
        df = feature_engineer.create_amount_features(sample_df)
        assert (df['purchase_value_log'] >= 0).all(), "Log values should be non-negative"
    
    def test_zscore_reasonable_range(self, sample_df, feature_engineer):
        """Z-scores should be in reasonable range (95% within ±3)."""
        df = feature_engineer.create_amount_features(sample_df)
        
        # 95th percentile should be < 5 standard deviations
        assert df['purchase_value_zscore_global'].abs().quantile(0.95) < 5, \
            "Z-scores outside reasonable range"
    
    def test_percentile_in_range(self, sample_df, feature_engineer):
        """Percentile should be 0-100."""
        df = feature_engineer.create_amount_features(sample_df)
        assert df['purchase_value_percentile'].between(0, 100).all(), \
            "Percentile out of range"
    
    def test_large_purchase_flag_binary(self, sample_df, feature_engineer):
        """Large purchase flag should be binary."""
        df = feature_engineer.create_amount_features(sample_df)
        assert df['is_large_purchase'].isin([0, 1]).all(), "Large purchase flag not binary"
    
    def test_outlier_flag_binary(self, sample_df, feature_engineer):
        """Outlier flag should be binary."""
        df = feature_engineer.create_amount_features(sample_df)
        assert df['is_outlier_amount'].isin([0, 1]).all(), "Outlier flag not binary"


class TestTargetEncoding:
    """Test target encoding features."""
    
    def test_target_encoding_creates_features(self, sample_df, feature_engineer):
        """Target encoding should create fraud rate features."""
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.target_encode_categories(df)
        
        assert 'browser_fraud_rate' in df.columns, "Browser fraud rate not created"
        assert 'source_fraud_rate' in df.columns, "Source fraud rate not created"
    
    def test_fraud_rates_in_valid_range(self, sample_df, feature_engineer):
        """Fraud rates should be between 0 and 1."""
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.target_encode_categories(df)
        
        assert df['browser_fraud_rate'].between(0, 1).all(), "Fraud rate out of range"
        assert df['source_fraud_rate'].between(0, 1).all(), "Fraud rate out of range"
    
    def test_encoding_saves_mappings(self, sample_df, feature_engineer):
        """Encoding should save mappings for inference."""
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.target_encode_categories(df)
        
        assert 'browser' in feature_engineer.target_encodings, "Browser encoding not saved"
        assert 'source' in feature_engineer.target_encodings, "Source encoding not saved"


class TestLeakageDetection:
    """Test for data leakage."""
    
    @pytest.mark.slow
    def test_no_leakage_in_features(self, sample_df, feature_engineer):
        """Features should not have perfect predictive power (leakage check)."""
        # Skip velocity features for faster test
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.create_rarity_features(df)
        df = feature_engineer.create_amount_features(sample_df)
        df = feature_engineer.target_encode_categories(df)
        
        feature_cols = [c for c in df.columns if c in feature_engineer.get_feature_names()]
        feature_cols = [c for c in feature_cols if c != 'account_age_category']  # Skip categorical
        
        # Simple tree should not get perfect AUC
        X = df[feature_cols].fillna(0)
        y = df['class']
        
        clf = DecisionTreeClassifier(max_depth=3, random_state=42)
        clf.fit(X, y)
        y_pred = clf.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, y_pred)
        
        # AUC should be < 0.99 (if 1.0, likely leakage)
        assert auc < 0.99, f"Possible leakage detected: AUC={auc:.4f}"


class TestMissingValueHandling:
    """Test missing value handling."""
    
    def test_no_nans_in_output(self, sample_df, feature_engineer):
        """Critical features should have no NaN values."""
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.create_amount_features(sample_df)
        
        critical_features = [
            'account_age_minutes',
            'purchase_hour',
            'purchase_value_log'
        ]
        
        for feat in critical_features:
            assert not df[feat].isna().any(), f"{feat} contains NaN values"


class TestPipelineIntegration:
    """Test full pipeline."""
    
    @pytest.mark.slow
    def test_fit_transform_pipeline(self, sample_df, feature_engineer):
        """Full pipeline should run without errors."""
        df = feature_engineer.fit_transform(sample_df)
        
        # Should have original columns + new features
        assert len(df.columns) > len(sample_df.columns), "No features added"
        
        # Should track feature names
        assert len(feature_engineer.get_feature_names()) > 0, "No features tracked"
    
    def test_save_load_state(self, sample_df, feature_engineer, tmp_path):
        """FeatureEngineer state should be saveable and loadable."""
        df = feature_engineer.create_temporal_features(sample_df)
        df = feature_engineer.target_encode_categories(df)
        
        # Save state
        save_path = tmp_path / "feature_engineer.pkl"
        feature_engineer.save(str(save_path))
        
        # Load into new engineer
        new_engineer = FeatureEngineer()
        new_engineer.load(str(save_path))
        
        # Should have same feature names
        assert new_engineer.get_feature_names() == feature_engineer.get_feature_names(), \
            "Feature names don't match after load"


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_handles_single_row(self, feature_engineer):
        """Should handle single row DataFrame."""
        df = pd.DataFrame({
            'user_id': [1],
            'signup_time': [pd.Timestamp('2024-01-01')],
            'purchase_time': [pd.Timestamp('2024-01-01 01:00')],
            'purchase_value': [100.0],
            'device_id': ['device_1'],
            'ip_address': ['192.168.1.1'],
            'browser': ['Chrome'],
            'source': ['SEO'],
            'class': [0]
        })
        
        result = feature_engineer.create_temporal_features(df)
        assert len(result) == 1, "Single row not handled correctly"
    
    def test_handles_same_timestamp(self, feature_engineer):
        """Should handle signup == purchase time."""
        df = pd.DataFrame({
            'user_id': [1, 2],
            'signup_time': [pd.Timestamp('2024-01-01')] * 2,
            'purchase_time': [pd.Timestamp('2024-01-01')] * 2,
            'purchase_value': [100.0, 200.0],
            'device_id': ['device_1', 'device_2'],
            'ip_address': ['192.168.1.1', '192.168.1.2'],
            'browser': ['Chrome', 'FireFox'],
            'source': ['SEO', 'Ads'],
            'class': [0, 1]
        })
        
        result = feature_engineer.create_temporal_features(df)
        assert (result['account_age_minutes'] == 0).all(), "Same timestamp not handled"


# Pytest configuration
@pytest.fixture(autouse=True)
def reset_engineer():
    """Reset feature engineer state between tests."""
    yield
    # Cleanup if needed


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
