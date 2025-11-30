"""
Data Quality Gates for CI/CD Pipeline

Validates data quality thresholds for production deployment.

Author: Fraud Detection Team
Date: 2025-11-30
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Tuple
from datetime import datetime, timedelta

import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


class DataQualityGate:
    """
    Data quality validation for CI/CD pipeline.
    
    Runs checks to ensure data meets production standards before deployment.
    """
    
    def __init__(
        self,
        max_missing_pct: float = 0.05,
        min_fraud_ratio: float = 0.05,
        max_fraud_ratio: float = 0.15
    ):
        """
        Initialize quality gate.
        
        Args:
            max_missing_pct: Maximum allowed missing value percentage
            min_fraud_ratio: Minimum expected fraud ratio
            max_fraud_ratio: Maximum expected fraud ratio
        """
        self.max_missing_pct = max_missing_pct
        self.min_fraud_ratio = min_fraud_ratio
        self.max_fraud_ratio = max_fraud_ratio
    
    def check_schema_compliance(
        self,
        df: pd.DataFrame,
        schema_path: str
    ) -> Tuple[bool, str]:
        """
        Verify data matches expected schema.
        
        Args:
            df: DataFrame to validate
            schema_path: Path to JSON schema
            
        Returns:
            (passed, message)
        """
        try:
            with open(schema_path, 'r') as f:
                schema = json.load(f)
            
            required_cols = schema['required_columns']
            missing_cols = set(required_cols) - set(df.columns)
            
            if missing_cols:
                return False, f"Missing columns: {missing_cols}"
            
            return True, "All required columns present"
            
        except Exception as e:
            return False, f"Schema check failed: {str(e)}"
    
    def check_missing_values_threshold(self, df: pd.DataFrame) -> Tuple[bool, str]:
        """
        Verify missing values are below threshold.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            (passed, message)
        """
        missing_pct = (df.isnull().sum() / len(df)) * 100
        violations = missing_pct[missing_pct > self.max_missing_pct * 100]
        
        if len(violations) > 0:
            msg = f"Columns exceed {self.max_missing_pct*100}% missing: {dict(violations)}"
            return False, msg
        
        max_missing = missing_pct.max()
        return True, f"Max missing: {max_missing:.2f}%"
    
    def check_fraud_ratio(
        self,
        df: pd.DataFrame,
        target_col: str = 'class'
    ) -> Tuple[bool, str]:
        """
        Verify fraud ratio is in expected range.
        
        Args:
            df: DataFrame to validate
            target_col: Name of target column
            
        Returns:
            (passed, message)
        """
        if target_col not in df.columns:
            return False, f"Target column '{target_col}' not found"
        
        fraud_ratio = df[target_col].mean()
        
        if fraud_ratio < self.min_fraud_ratio or fraud_ratio > self.max_fraud_ratio:
            msg = f"Fraud ratio {fraud_ratio*100:.2f}% outside [{self.min_fraud_ratio*100:.0f}%, {self.max_fraud_ratio*100:.0f}%]"
            return False, msg
        
        return True, f"Fraud ratio: {fraud_ratio*100:.2f}%"
    
    def check_temporal_integrity(self, df: pd.DataFrame) -> Tuple[bool, str]:
        """
        Verify temporal constraints.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            (passed, message)
        """
        required_cols = ['signup_time', 'purchase_time']
        
        if not all(col in df.columns for col in required_cols):
            return False, "Missing temporal columns"
        
        violations = (df['signup_time'] > df['purchase_time']).sum()
        
        if violations > 0:
            return False, f"{violations} temporal integrity violations"
        
        return True, "No violations"
    
    def check_data_freshness(
        self,
        df: pd.DataFrame,
        days_old_max: int = 30
    ) -> Tuple[bool, str]:
        """
        Verify data is not too old.
        
        Args:
            df: DataFrame to validate
            days_old_max: Maximum age in days
            
        Returns:
            (passed, message)
        """
        if 'purchase_time' not in df.columns:
            return False, "purchase_time column not found"
        
        most_recent = df['purchase_time'].max()
        days_old = (pd.Timestamp.now() - most_recent).days
        
        if days_old > days_old_max:
            return False, f"Data is {days_old} days old (max: {days_old_max})"
        
        return True, f"Data is {days_old} days old"
    
    def run_all_checks(self, df: pd.DataFrame, schema_path: str) -> bool:
        """
        Run all quality checks and print results.
        
        Args:
            df: DataFrame to validate
            schema_path: Path to schema JSON
            
        Returns:
            True if all checks passed
        """
        logger.info("\n" + "="*70)
        logger.info("DATA QUALITY GATE - CI/CD VALIDATION")
        logger.info("="*70)
        
        checks = [
            ("Schema Compliance", self.check_schema_compliance(df, schema_path)),
            ("Missing Values", self.check_missing_values_threshold(df)),
            ("Fraud Ratio", self.check_fraud_ratio(df)),
            ("Temporal Integrity", self.check_temporal_integrity(df)),
            ("Data Freshness", self.check_data_freshness(df))
        ]
        
        # Print results table
        logger.info(f"\n{'Check Name':<25} {'Status':<10} {'Message':<35}")
        logger.info("-" * 70)
        
        all_passed = True
        for check_name, (passed, message) in checks:
            status = "✓ PASS" if passed else "✗ FAIL"
            color = "\033[92m" if passed else "\033[91m"  # Green/Red
            reset = "\033[0m"
            
            logger.info(f"{check_name:<25} {color}{status:<10}{reset} {message:<35}")
            
            if not passed:
                all_passed = False
        
        logger.info("\n" + "="*70)
        
        if all_passed:
            logger.info("✅ ALL QUALITY CHECKS PASSED - READY FOR DEPLOYMENT")
        else:
            logger.info("❌ QUALITY CHECKS FAILED - DEPLOYMENT BLOCKED")
        
        logger.info("="*70 + "\n")
        
        return all_passed


def main():
    """CLI entry point for quality gate."""
    parser = argparse.ArgumentParser(description='Run data quality gate checks')
    parser.add_argument('--data-path', type=str, required=True,
                        help='Path to data file (parquet/csv)')
    parser.add_argument('--schema-path', type=str, required=True,
                        help='Path to JSON schema file')
    parser.add_argument('--max-missing', type=float, default=0.05,
                        help='Max missing value percentage (default: 0.05)')
    parser.add_argument('--min-fraud', type=float, default=0.05,
                        help='Min fraud ratio (default: 0.05)')
    parser.add_argument('--max-fraud', type=float, default=0.15,
                        help='Max fraud ratio (default: 0.15)')
    
    args = parser.parse_args()
    
    try:
        # Load data
        logger.info(f"Loading data from: {args.data_path}")
        if args.data_path.endswith('.parquet'):
            df = pd.read_parquet(args.data_path)
        else:
            df = pd.read_csv(args.data_path)
        
        logger.info(f"Loaded {len(df):,} records")
        
        # Run quality gate
        gate = DataQualityGate(
            max_missing_pct=args.max_missing,
            min_fraud_ratio=args.min_fraud,
            max_fraud_ratio=args.max_fraud
        )
        
        passed = gate.run_all_checks(df, args.schema_path)
        
        return 0 if passed else 1
        
    except Exception as e:
        logger.error(f"Quality gate failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
