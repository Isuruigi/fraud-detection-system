"""
Training Pipeline for Fraud Detection Models

Handles cross-validation, hyperparameter tuning, and model evaluation.

Author: Fraud Detection Team
Date: 2025-11-30
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns

from src.models.fraud_model import FraudDetectionModel
from src.features.engineer import FeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_and_prepare_data(data_path: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Load data and separate features from target.
    
    Args:
        data_path: Path to parquet file with features
        
    Returns:
        (X, y, feature_names)
    """
    logger.info(f"Loading data from: {data_path}")
    df = pd.read_parquet(data_path)
    
    # Separate features and target
    target_col = 'class'
    exclude_cols = [
        target_col, 'user_id', 'signup_time', 'purchase_time',
        'device_id', 'ip_address', 'browser', 'source', 'sex',
        'account_age_category'  # Categorical, handle separately
    ]
    
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    # Handle any remaining NaNs
    X = X.fillna(0)
    
    logger.info(f"Features: {len(feature_cols)}, Samples: {len(X)}")
    logger.info(f"Fraud ratio: {y.mean():.4f}")
    
    return X, y, feature_cols


def cross_validate_model(
    model_type: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_folds: int = 5,
    cost_fp: float = 5.0,
    cost_fn: float = 100.0,
    hyperparams: Dict = None
) -> Dict:
    """
    Perform stratified k-fold cross-validation.
    
    Args:
        model_type: Type of model
        X: Features
        y: Target
        n_folds: Number of CV folds
        cost_fp: False positive cost
        cost_fn: False negative cost
        hyperparams: Model hyperparameters
        
    Returns:
        CV results dictionary
    """
    logger.info(f"Running {n_folds}-fold cross-validation for {model_type}...")
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    cv_metrics = {
        'auc': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'total_cost': []
    }
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        logger.info(f"  Fold {fold}/{n_folds}...")
        
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Train model
        model = FraudDetectionModel(
            model_type=model_type,
            cost_fp=cost_fp,
            cost_fn=cost_fn
        )
        model.fit(X_train, y_train, hyperparams=hyperparams)
        
        # Evaluate
        metrics = model.evaluate(X_val, y_val)
        
        for key in cv_metrics:
            cv_metrics[key].append(metrics[key])
    
    # Aggregate results
    cv_results = {}
    for key, values in cv_metrics.items():
        cv_results[f'cv_mean_{key}'] = np.mean(values)
        cv_results[f'cv_std_{key}'] = np.std(values)
    
    logger.info(f"✓ CV complete - Mean AUC: {cv_results['cv_mean_auc']:.4f} ± {cv_results['cv_std_auc']:.4f}")
    
    return cv_results


def train_final_model(
    model_type: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cost_fp: float = 5.0,
    cost_fn: float = 100.0,
    hyperparams: Dict = None,
    output_dir: str = 'artifacts/models'
) -> Tuple[FraudDetectionModel, Dict]:
    """
    Train final model on full training set and evaluate on test set.
    
    Args:
        model_type: Type of model
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        cost_fp: False positive cost
        cost_fn: False negative cost
        hyperparams: Model hyperparameters
        output_dir: Directory to save model
        
    Returns:
        (trained_model, test_metrics)
    """
    logger.info(f"Training final {model_type} model...")
    
    # Train model
    model = FraudDetectionModel(
        model_type=model_type,
        cost_fp=cost_fp,
        cost_fn=cost_fn
    )
    model.fit(X_train, y_train, hyperparams=hyperparams)
    
    # Evaluate on test set
    test_metrics = model.evaluate(X_test, y_test)
    
    logger.info(f"Test AUC: {test_metrics['auc']:.4f}")
    logger.info(f"Test Precision: {test_metrics['precision']:.4f}")
    logger.info(f"Test Recall: {test_metrics['recall']:.4f}")
    logger.info(f"Test F1: {test_metrics['f1']:.4f}")
    logger.info(f"Optimal Threshold: {test_metrics['threshold']:.4f}")
    
    # Save model
    model_path = Path(output_dir) / f'{model_type}_model.pkl'
    model.save(str(model_path))
    
    return model, test_metrics


def create_evaluation_plots(
    model: FraudDetectionModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str = 'artifacts/evaluation'
) -> None:
    """
    Create evaluation visualizations.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        output_dir: Directory to save plots
    """
    logger.info("Creating evaluation plots...")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    y_proba = model.predict_proba(X_test)
    
    # 1. ROC Curve
    from sklearn.metrics import roc_curve, auc
    
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.scatter([fpr[np.argmin(np.abs(thresholds - model.optimal_threshold))]],
                [tpr[np.argmin(np.abs(thresholds - model.optimal_threshold))]],
                color='red', s=100, label=f'Optimal (th={model.optimal_threshold:.2f})', zorder=5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model.model_type}')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/roc_curve_{model.model_type}.png', dpi=100)
    plt.close()
    
    # 2. Confusion Matrix
    from sklearn.metrics import confusion_matrix
    
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Confusion Matrix - {model.model_type}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/confusion_matrix_{model.model_type}.png', dpi=100)
    plt.close()
    
    # 3. Feature Importance (top 15)
    importance_df = model.get_feature_importance().head(15)
    
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(importance_df)), importance_df['importance'])
    plt.yticks(range(len(importance_df)), importance_df['feature'])
    plt.xlabel('Importance')
    plt.title(f'Top 15 Feature Importance - {model.model_type}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/feature_importance_{model.model_type}.png', dpi=100)
    plt.close()
    
    logger.info(f"✓ Saved evaluation plots to {output_dir}/")


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train fraud detection models')
    parser.add_argument('--data-path', type=str, default='data/processed/features_v1.parquet')
    parser.add_argument('--model-types', type=str, default='logistic,xgboost',
                        help='Comma-separated list of model types')
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--cost-fp', type=float, default=5.0)
    parser.add_argument('--cost-fn', type=float, default=100.0)
    parser.add_argument('--output-dir', type=str, default='artifacts')
    
    args = parser.parse_args()
    
    try:
        # Load data
        X, y, feature_names = load_and_prepare_data(args.data_path)
        
        # Train/test split
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=42, stratify=y
        )
        
        logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")
        
        # Parse model types
        model_types = [m.strip() for m in args.model_types.split(',')]
        
        results = {}
        
        for model_type in model_types:
            logger.info("="*60)
            logger.info(f"TRAINING: {model_type.upper()}")
            logger.info("="*60)
            
            # Cross-validation
            cv_results = cross_validate_model(
                model_type, X_train, y_train,
                n_folds=args.n_folds,
                cost_fp=args.cost_fp,
                cost_fn=args.cost_fn
            )
            
            # Train final model
            model, test_metrics = train_final_model(
                model_type, X_train, y_train, X_test, y_test,
                cost_fp=args.cost_fp,
                cost_fn=args.cost_fn,
                output_dir=f'{args.output_dir}/models'
            )
            
            # Create plots
            create_evaluation_plots(
                model, X_test, y_test,
                output_dir=f'{args.output_dir}/evaluation'
            )
            
            # Store results
            results[model_type] = {
                'cv_results': cv_results,
                'test_metrics': test_metrics
            }
        
        # Save results
        results_path = f'{args.output_dir}/training_results.json'
        Path(results_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy types for JSON serialization
        def convert_types(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            return obj
        
        results = convert_types(results)
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"\n✓ Training complete! Results saved to {results_path}")
        
        # Print summary
        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        for model_type, res in results.items():
            print(f"\n{model_type.upper()}:")
            print(f"  CV AUC: {res['cv_results']['cv_mean_auc']:.4f} ± {res['cv_results']['cv_std_auc']:.4f}")
            print(f"  Test AUC: {res['test_metrics']['auc']:.4f}")
            print(f"  Test Precision: {res['test_metrics']['precision']:.4f}")
            print(f"  Test Recall: {res['test_metrics']['recall']:.4f}")
            print(f"  Test Cost: ${res['test_metrics']['total_cost']:.2f}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
