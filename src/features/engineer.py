"""
Feature Engineering Module for Fraud Detection System

Creates comprehensive fraud detection features including temporal, velocity,
rarity, amount-based features, and target encoding.

Author: Fraud Detection Team
Date: 2025-11-29
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Comprehensive feature engineering pipeline for fraud detection.
    
    Includes:
    - Temporal features (account age, time-based patterns)
    - Velocity features (transaction counts and amounts over time windows)
    - Rarity features (device/IP first-seen indicators and frequency)
    - Amount features (log transforms, z-scores, percentiles)
    - Target encoding (K-Fold encoded fraud rates)
    """
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize Feature Engineer.
        
        Args:
            random_seed (int): Random seed for reproducibility
        """
        self.random_seed = random_seed
        self.feature_names: List[str] = []
        self.target_encodings: Dict = {}
        self.global_stats: Dict = {}
        logger.info(f"FeatureEngineer initialized (seed={random_seed})")
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create temporal features from timestamp data.
        
        Features created:
        - account_age_minutes: Time between signup and purchase
        - purchase_hour: Hour of day (0-23)
        - purchase_day_of_week: Day of week (0=Monday, 6=Sunday)
        - is_weekend: Binary indicator for weekend
        - is_night: Binary indicator for night hours (22-6)
        - account_age_category: Categorical age bucket
        
        Args:
            df (pd.DataFrame): Input DataFrame with signup_time and purchase_time
            
        Returns:
            pd.DataFrame: DataFrame with added temporal features
        """
        logger.info("Creating temporal features...")
        df = df.copy()
        
        # 1. Account age in minutes
        df['account_age_minutes'] = (
            df['purchase_time'] - df['signup_time']
        ).dt.total_seconds() / 60
        
        # Validate no negative ages
        negative_ages = (df['account_age_minutes'] < 0).sum()
        if negative_ages > 0:
            logger.warning(f"Found {negative_ages} records with negative account age!")
            df.loc[df['account_age_minutes'] < 0, 'account_age_minutes'] = 0
        
        # 2. Purchase hour (0-23)
        df['purchase_hour'] = df['purchase_time'].dt.hour
        
        # 3. Purchase day of week (0=Monday, 6=Sunday)
        df['purchase_day_of_week'] = df['purchase_time'].dt.dayofweek
        
        # 4. Is weekend (Saturday=5, Sunday=6)
        df['is_weekend'] = (df['purchase_day_of_week'] >= 5).astype(int)
        
        # 5. Is night (22:00 - 06:00)
        df['is_night'] = ((df['purchase_hour'] >= 22) | (df['purchase_hour'] <= 6)).astype(int)
        
        # 6. Account age category
        df['account_age_category'] = pd.cut(
            df['account_age_minutes'],
            bins=[0, 24*60, 30*24*60, float('inf')],
            labels=['new', 'established', 'loyal'],
            include_lowest=True
        )
        
        # Track feature names
        new_features = [
            'account_age_minutes', 'purchase_hour', 'purchase_day_of_week',
            'is_weekend', 'is_night', 'account_age_category'
        ]
        self.feature_names.extend(new_features)
        
        logger.info(f"✓ Created {len(new_features)} temporal features")
        logger.info(f"  Account age range: {df['account_age_minutes'].min():.0f} - {df['account_age_minutes'].max():.0f} minutes")
        
        return df
    
    def create_velocity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create velocity features using rolling windows.
        
        CRITICAL: Implements left-closed windows to prevent data leakage.
        Only includes transactions BEFORE the current one.
        
        Features created (for device_id and ip_address):
        - {entity}_txn_count_1h: Transaction count in past 1 hour
        - {entity}_txn_amount_1h: Transaction sum in past 1 hour
        - {entity}_txn_count_24h: Transaction count in past 24 hours
        - {entity}_txn_amount_24h: Transaction sum in past 24 hours
        
        Args:
            df (pd.DataFrame): Input DataFrame sorted by purchase_time
            
        Returns:
            pd.DataFrame: DataFrame with added velocity features
        """
        logger.info("Creating velocity features (preventing data leakage)...")
        df = df.copy().sort_values('purchase_time').reset_index(drop=True)
        
        entities = ['device_id', 'ip_address']
        windows = [
            ('1h', pd.Timedelta(hours=1)),
            ('24h', pd.Timedelta(hours=24))
        ]
        
        for entity in entities:
            logger.info(f"  Processing {entity}...")
            
            for window_name, window_size in tqdm(windows, desc=f"{entity} windows"):
                count_col = f'{entity}_txn_count_{window_name}'
                amount_col = f'{entity}_txn_amount_{window_name}'
                
                # Initialize with zeros
                df[count_col] = 0
                df[amount_col] = 0.0
                
                # Group by entity
                for entity_value, group_idx in df.groupby(entity).groups.items():
                    if pd.isna(entity_value):
                        continue
                    
                    group = df.loc[group_idx].copy()
                    
                    # For each transaction, count/sum transactions in the window BEFORE it
                    for i, (idx, row) in enumerate(group.iterrows()):
                        current_time = row['purchase_time']
                        window_start = current_time - window_size
                        
                        # Get all transactions BEFORE current (exclude current row)
                        prior_txns = group.iloc[:i]  # Only previous transactions
                        
                        # Filter to window
                        in_window = prior_txns[
                            (prior_txns['purchase_time'] >= window_start) &
                            (prior_txns['purchase_time'] < current_time)
                        ]
                        
                        df.loc[idx, count_col] = len(in_window)
                        df.loc[idx, amount_col] = in_window['purchase_value'].sum()
                
                self.feature_names.extend([count_col, amount_col])
        
        # Log statistics
        for entity in entities:
            for window_name, _ in windows:
                count_col = f'{entity}_txn_count_{window_name}'
                amount_col = f'{entity}_txn_amount_{window_name}'
                
                logger.info(f"  {count_col}: min={df[count_col].min()}, "
                           f"max={df[count_col].max()}, mean={df[count_col].mean():.2f}")
        
        logger.info(f"✓ Created {len(entities) * len(windows) * 2} velocity features")
        
        return df
    
    def create_rarity_features(self, df: pd.DataFrame, lookback_days: int = 7) -> pd.DataFrame:
        """
        Create rarity features indicating how common/rare a device or IP is.
        
        Features created:
        - device_id_rarity_rank: Frequency rank (1=most common)
        - ip_address_rarity_rank: Frequency rank (1=most common)
        - is_device_first_seen: 1 if first transaction from device
        - is_ip_first_seen: 1 if first transaction from IP
        
        Args:
            df (pd.DataFrame): Input DataFrame
            lookback_days (int): Days to look back for frequency calculation
            
        Returns:
            pd.DataFrame: DataFrame with added rarity features
        """
        logger.info(f"Creating rarity features (lookback={lookback_days} days)...")
        df = df.copy().sort_values('purchase_time').reset_index(drop=True)
        
        cutoff_time = df['purchase_time'].min() + pd.Timedelta(days=lookback_days)
        recent_df = df[df['purchase_time'] <= cutoff_time]
        
        # Device rarity
        device_freq = recent_df['device_id'].value_counts()
        df['device_id_rarity_rank'] = df['device_id'].map(
            device_freq.rank(ascending=False, method='dense')
        ).fillna(device_freq.max() + 1)
        
        # IP rarity
        ip_freq = recent_df['ip_address'].value_counts()
        df['ip_address_rarity_rank'] = df['ip_address'].map(
            ip_freq.rank(ascending=False, method='dense')
        ).fillna(ip_freq.max() + 1)
        
        # First-seen indicators
        df['is_device_first_seen'] = 0
        df['is_ip_first_seen'] = 0
        
        # Mark first occurrence of each device/IP
        df.loc[df.groupby('device_id')['purchase_time'].idxmin(), 'is_device_first_seen'] = 1
        df.loc[df.groupby('ip_address')['purchase_time'].idxmin(), 'is_ip_first_seen'] = 1
        
        new_features = [
            'device_id_rarity_rank', 'ip_address_rarity_rank',
            'is_device_first_seen', 'is_ip_first_seen'
        ]
        self.feature_names.extend(new_features)
        
        logger.info(f"✓ Created {len(new_features)} rarity features")
        logger.info(f"  Device first-seen: {df['is_device_first_seen'].sum()} records")
        logger.info(f"  IP first-seen: {df['is_ip_first_seen'].sum()} records")
        
        return df
    
    def create_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create amount-based features from purchase_value.
        
        Features created:
        - purchase_value_log: Log transform
        - purchase_value_zscore_global: Global z-score
        - purchase_value_zscore_user: Per-user z-score (expanding window)
        - purchase_value_percentile: Global percentile (0-100)
        - is_large_purchase: 1 if > 95th percentile
        - is_outlier_amount: 1 if |z-score| > 3
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with added amount features
        """
        logger.info("Creating amount features...")
        df = df.copy().sort_values('purchase_time').reset_index(drop=True)
        
        # 1. Log transform
        df['purchase_value_log'] = np.log1p(df['purchase_value'])
        
        # 2. Global z-score
        global_mean = df['purchase_value'].mean()
        global_std = df['purchase_value'].std()
        df['purchase_value_zscore_global'] = (
            (df['purchase_value'] - global_mean) / global_std
        )
        
        # Store for inference
        self.global_stats['purchase_value_mean'] = global_mean
        self.global_stats['purchase_value_std'] = global_std
        
        # 3. Per-user z-score (expanding window)
        df['purchase_value_zscore_user'] = 0.0
        for user_id, group_idx in tqdm(df.groupby('user_id').groups.items(), desc="User z-scores"):
            group = df.loc[group_idx].copy()
            
            for i, (idx, row) in enumerate(group.iterrows()):
                # Use only previous transactions
                prior_txns = group.iloc[:i]
                
                if len(prior_txns) >= 3:  # Minimum history
                    user_mean = prior_txns['purchase_value'].mean()
                    user_std = prior_txns['purchase_value'].std()
                    if user_std > 0:
                        z_score = (row['purchase_value'] - user_mean) / user_std
                    else:
                        z_score = df.loc[idx, 'purchase_value_zscore_global']
                else:
                    # Fall back to global
                    z_score = df.loc[idx, 'purchase_value_zscore_global']
                
                df.loc[idx, 'purchase_value_zscore_user'] = z_score
        
        # 4. Percentile rank
        df['purchase_value_percentile'] = df['purchase_value'].rank(pct=True) * 100
        
        # 5. Large purchase indicator (> 95th percentile)
        threshold_95 = df['purchase_value'].quantile(0.95)
        df['is_large_purchase'] = (df['purchase_value'] > threshold_95).astype(int)
        
        # 6. Outlier indicator (|z-score| > 3)
        df['is_outlier_amount'] = (
            df['purchase_value_zscore_global'].abs() > 3
        ).astype(int)
        
        new_features = [
            'purchase_value_log', 'purchase_value_zscore_global',
            'purchase_value_zscore_user', 'purchase_value_percentile',
            'is_large_purchase', 'is_outlier_amount'
        ]
        self.feature_names.extend(new_features)
        
        logger.info(f"✓ Created {len(new_features)} amount features")
        logger.info(f"  Large purchases: {df['is_large_purchase'].sum()} records")
        logger.info(f"  Amount outliers: {df['is_outlier_amount'].sum()} records")
        
        return df
    
    def target_encode_categories(
        self,
        df: pd.DataFrame,
        cat_cols: List[str] = None,
        target_col: str = 'class',
        n_folds: int = 5,
        smoothing: float = 10.0
    ) -> pd.DataFrame:
        """
        K-Fold target encoding with smoothing to prevent leakage.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            cat_cols (List[str]): Categorical columns to encode (default: browser, source)
            target_col (str): Target column name
            n_folds (int): Number of folds for cross-validation
            smoothing (float): Smoothing parameter for rare categories
            
        Returns:
            pd.DataFrame: DataFrame with target-encoded features
        """
        if cat_cols is None:
            cat_cols = ['browser', 'source']
        
        logger.info(f"Target encoding {len(cat_cols)} categorical columns (K-Fold, n={n_folds})...")
        df = df.copy()
        
        for col in cat_cols:
            logger.info(f"  Encoding {col}...")
            
            # Initialize encoded column
            encoded_col = f'{col}_fraud_rate'
            df[encoded_col] = 0.0
            
            # Global target mean for fallback
            global_mean = df[target_col].mean()
            
            # K-Fold encoding
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=self.random_seed)
            
            for fold_idx, (train_idx, val_idx) in enumerate(kf.split(df)):
                # Calculate target mean for each category using train fold
                train_data = df.iloc[train_idx]
                
                # Group stats: count and sum
                cat_stats = train_data.groupby(col)[target_col].agg(['sum', 'count'])
                
                # Smoothed encoding: (sum + smoothing * global_mean) / (count + smoothing)
                cat_encoding = (
                    (cat_stats['sum'] + smoothing * global_mean) /
                    (cat_stats['count'] + smoothing)
                )
                
                # Apply to validation fold
                df.loc[val_idx, encoded_col] = df.loc[val_idx, col].map(cat_encoding).fillna(global_mean)
            
            # Store encoding for inference (use full dataset)
            full_stats = df.groupby(col)[target_col].agg(['sum', 'count'])
            full_encoding = (
                (full_stats['sum'] + smoothing * global_mean) /
                (full_stats['count'] + smoothing)
            )
            self.target_encodings[col] = {
                'encoding': full_encoding.to_dict(),
                'global_mean': global_mean,
                'smoothing': smoothing
            }
            
            self.feature_names.append(encoded_col)
            
            logger.info(f"    {encoded_col}: min={df[encoded_col].min():.4f}, "
                       f"max={df[encoded_col].max():.4f}, mean={df[encoded_col].mean():.4f}")
        
        logger.info(f"✓ Created {len(cat_cols)} target-encoded features")
        
        return df
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Complete feature engineering pipeline (training).
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with all engineered features
        """
        logger.info("="*60)
        logger.info("FEATURE ENGINEERING PIPELINE - FIT & TRANSFORM")
        logger.info("="*60)
        
        df = self.create_temporal_features(df)
        df = self.create_velocity_features(df)
        df = self.create_rarity_features(df)
        df = self.create_amount_features(df)
        df = self.target_encode_categories(df)
        
        logger.info("="*60)
        logger.info(f"✓ PIPELINE COMPLETE - Created {len(self.feature_names)} features")
        logger.info("="*60)
        
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply feature engineering for inference (no target variable).
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with engineered features
        """
        logger.info("Applying feature engineering for inference...")
        
        df = self.create_temporal_features(df)
        # Note: Velocity and rarity features need historical data context
        df = self.create_amount_features(df)
        
        # Apply saved target encodings
        for col, encoding_info in self.target_encodings.items():
            encoded_col = f'{col}_fraud_rate'
            df[encoded_col] = df[col].map(encoding_info['encoding']).fillna(
                encoding_info['global_mean']
            )
        
        logger.info(f"✓ Inference transformation complete")
        
        return df
    
    def get_feature_names(self) -> List[str]:
        """Return list of all engineered feature names."""
        return self.feature_names.copy()
    
    def save(self, path: str) -> None:
        """
        Save FeatureEngineer state for inference.
        
        Args:
            path (str): Path to save pickle file
        """
        state = {
            'feature_names': self.feature_names,
            'target_encodings': self.target_encodings,
            'global_stats': self.global_stats,
            'random_seed': self.random_seed
        }
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        
        logger.info(f"FeatureEngineer saved to: {path}")
    
    def load(self, path: str) -> None:
        """
        Load FeatureEngineer state from file.
        
        Args:
            path (str): Path to pickle file
        """
        with open(path, 'rb') as f:
            state = pickle.load(f)
        
        self.feature_names = state['feature_names']
        self.target_encodings = state['target_encodings']
        self.global_stats = state['global_stats']
        self.random_seed = state['random_seed']
        
        logger.info(f"FeatureEngineer loaded from: {path}")
        logger.info(f"  Features: {len(self.feature_names)}")


if __name__ == "__main__":
    # Quick test
    logger.info("Running feature engineering test...")
    
    df = pd.read_parquet('data/processed/fraud_data_latest.parquet')
    logger.info(f"Loaded {len(df)} records")
    
    engineer = FeatureEngineer()
    df_featured = engineer.fit_transform(df)
    
    logger.info(f"\nEngineered features ({len(engineer.get_feature_names())}):")
    for feat in engineer.get_feature_names():
        print(f"  - {feat}")
    
    # Save features
    output_path = 'data/processed/features_v1.parquet'
    df_featured.to_parquet(output_path, index=False)
    logger.info(f"\nSaved features to: {output_path}")
    
    # Save engineer state
    engineer.save('artifacts/models/feature_engineer.pkl')
