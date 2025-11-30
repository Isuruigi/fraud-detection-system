"""
Model Performance Gate for CI/CD

Validates that trained models meet minimum performance thresholds before deployment.
Exit code 0 if all checks pass, 1 if any check fails.

Usage:
    python src/models/performance_gate.py \
        --model-path artifacts/models/xgboost_model.pkl \
        --test-data data/processed/test_set.parquet \
        --min-auc 0.75 \
        --min-precision 0.60 \
        --min-recall 0.70
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
import joblib
from typing import Dict, Tuple

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.fraud_model import FraudDetectionModel


class ModelPerformanceGate:
    """Validates model performance against thresholds for CI/CD"""
    
    def __init__(
        self,
        min_auc: float = 0.75,
        min_precision: float = 0.60,
        min_recall: float = 0.70,
        min_f1: float = 0.60
    ):
        self.min_auc = min_auc
        self.min_precision = min_precision
        self.min_recall = min_recall
        self.min_f1 = min_f1
        self.checks = []
        
    def check_metric(
        self, 
        metric_name: str, 
        actual: float, 
        threshold: float,
        higher_is_better: bool = True
    ) -> Tuple[bool, str]:
        """Check if metric meets threshold"""
        
        if higher_is_better:
            passed = actual >= threshold
            comparison = ">="
        else:
            passed = actual <= threshold
            comparison = "<="
        
        status = "✓ PASS" if passed else "✗ FAIL"
        color = "\033[92m" if passed else "\033[91m"  # Green or Red
        reset = "\033[0m"
        
        message = (
            f"{color}{status}{reset} {metric_name}: "
            f"{actual:.4f} {comparison} {threshold:.4f}"
        )
        
        self.checks.append({
            'check': metric_name,
            'passed': passed,
            'actual': actual,
            'threshold': threshold
        })
        
        return passed, message
    
    def validate_model(
        self,
        model: FraudDetectionModel,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> bool:
        """
        Validate model performance against all thresholds
        
        Returns:
            bool: True if all checks pass, False otherwise
        """
        
        print("\n" + "="*70)
        print("MODEL PERFORMANCE GATE - CI/CD VALIDATION")
        print("="*70)
        
        # Evaluate model
        metrics = model.evaluate(X_test, y_test)
        
        print(f"\nModel Type: {model.model_type}")
        print(f"Test Set Size: {len(y_test):,} ({y_test.sum():,} frauds)")
        print(f"Optimal Threshold: {metrics['threshold']:.4f}")
        
        print("\n" + "-"*70)
        print("PERFORMANCE CHECKS")
        print("-"*70)
        
        # Run checks
        all_passed = True
        
        passed, msg = self.check_metric("AUC-ROC", metrics['auc'], self.min_auc)
        print(msg)
        all_passed &= passed
        
        passed, msg = self.check_metric("Precision", metrics['precision'], self.min_precision)
        print(msg)
        all_passed &= passed
        
        passed, msg = self.check_metric("Recall", metrics['recall'], self.min_recall)
        print(msg)
        all_passed &= passed
        
        passed, msg = self.check_metric("F1-Score", metrics['f1'], self.min_f1)
        print(msg)
        all_passed &= passed
        
        # Additional informational metrics
        print("\n" + "-"*70)
        print("ADDITIONAL METRICS (INFORMATIONAL)")
        print("-"*70)
        
        print(f"True Positives (TP): {metrics['tp']:,}")
        print(f"False Positives (FP): {metrics['fp']:,}")
        print(f"True Negatives (TN): {metrics['tn']:,}")
        print(f"False Negatives (FN): {metrics['fn']:,}")
        print(f"Total Cost: ${metrics['total_cost']:,.2f}")
        
        # Final result
        print("\n" + "="*70)
        if all_passed:
            print("\033[92m✓ ALL CHECKS PASSED - MODEL APPROVED FOR DEPLOYMENT\033[0m")
        else:
            print("\033[91m✗ CHECKS FAILED - MODEL REJECTED\033[0m")
        print("="*70 + "\n")
        
        return all_passed


def main():
    parser = argparse.ArgumentParser(
        description='Validate model performance for CI/CD deployment'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='Path to trained model pickle file'
    )
    parser.add_argument(
        '--test-data',
        type=str,
        required=True,
        help='Path to test dataset (parquet)'
    )
    parser.add_argument(
        '--min-auc',
        type=float,
        default=0.75,
        help='Minimum AUC-ROC threshold (default: 0.75)'
    )
    parser.add_argument(
        '--min-precision',
        type=float,
        default=0.60,
        help='Minimum precision threshold (default: 0.60)'
    )
    parser.add_argument(
        '--min-recall',
        type=float,
        default=0.70,
        help='Minimum recall threshold (default: 0.70)'
    )
    parser.add_argument(
        '--min-f1',
        type=float,
        default=0.60,
        help='Minimum F1-score threshold (default: 0.60)'
    )
    
    args = parser.parse_args()
    
    try:
        # Load model
        print(f"\nLoading model from: {args.model_path}")
        model = FraudDetectionModel.load(args.model_path)
        
        # Load test data
        print(f"Loading test data from: {args.test_data}")
        df_test = pd.read_parquet(args.test_data)
        
        # Prepare features
        exclude_cols = [
            'class', 'user_id', 'signup_time', 'purchase_time',
            'device_id', 'ip_address', 'browser', 'source', 'sex',
            'account_age_category'
        ]
        
        feature_cols = [c for c in df_test.columns if c not in exclude_cols]
        X_test = df_test[feature_cols].fillna(0)
        y_test = df_test['class']
        
        # Validate
        gate = ModelPerformanceGate(
            min_auc=args.min_auc,
            min_precision=args.min_precision,
            min_recall=args.min_recall,
            min_f1=args.min_f1
        )
        
        all_passed = gate.validate_model(model, X_test, y_test)
        
        # Exit with appropriate code
        sys.exit(0 if all_passed else 1)
        
    except Exception as e:
        print(f"\n\033[91mERROR: {str(e)}\033[0m\n")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
