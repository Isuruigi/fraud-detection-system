"""
Data Validation Module for Fraud Detection System

Validates fraud detection dataset against defined schema and business rules.

Author: Fraud Detection Team  
Date: 2025-11-29
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime

import pandas as pd
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


class DataValidator:
    """Validates fraud detection data against schema and business rules."""
    
    def __init__(self, schema_path: str):
        """
        Initialize validator with schema.
        
        Args:
            schema_path (str): Path to JSON schema file
        """
        self.schema = self._load_schema(schema_path)
        self.validation_errors: List[str] = []
        logger.info(f"Validator initialized with schema: {schema_path}")
    
    def _load_schema(self, schema_path: str) -> Dict:
        """Load and parse JSON schema."""
        with open(schema_path, 'r') as f:
            schema = json.load(f)
        logger.info(f"Loaded schema with {len(schema['columns'])} column definitions")
        return schema
    
    def validate_schema(self, df: pd.DataFrame) -> List[str]:
        """
        Validate DataFrame against schema definition.
        
        Args:
            df (pd.DataFrame): DataFrame to validate
            
        Returns:
            List[str]: List of validation errors
        """
        errors = []
        logger.info("Validating schema compliance...")
        
        # Check required columns exist
        required_cols = self.schema['required_columns']
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")
        
        # Check data types for each column
        for col_name, col_spec in self.schema['columns'].items():
            if col_name not in df.columns:
                continue
                
            expected_type = col_spec['data_type']
            actual_dtype = df[col_name].dtype
            
            # Validate data type
            if expected_type == 'integer' and not pd.api.types.is_integer_dtype(actual_dtype):
                errors.append(f"{col_name}: Expected integer, got {actual_dtype}")
            elif expected_type == 'float' and not pd.api.types.is_float_dtype(actual_dtype):
                errors.append(f"{col_name}: Expected float, got {actual_dtype}")
            elif expected_type == 'datetime' and not pd.api.types.is_datetime64_any_dtype(actual_dtype):
                errors.append(f"{col_name}: Expected datetime, got {actual_dtype}")
            
            # Check nullable constraint
            if not col_spec.get('nullable', True):
                null_count = df[col_name].isnull().sum()
                if null_count > 0:
                    errors.append(f"{col_name}: Contains {null_count} null values (not allowed)")
            
            # Check categorical allowed values
            if expected_type == 'categorical' and 'allowed_values' in col_spec:
                invalid_values = set(df[col_name].dropna().unique()) - set(col_spec['allowed_values'])
                if invalid_values:
                    errors.append(f"{col_name}: Invalid values found: {invalid_values}")
            
            # Check integer constraints
            if expected_type == 'integer' and 'constraints' in col_spec:
                constraints = col_spec['constraints']
                if 'min_value' in constraints:
                    violations = (df[col_name] < constraints['min_value']).sum()
                    if violations > 0:
                        errors.append(f"{col_name}: {violations} values below min ({constraints['min_value']})")
                if 'max_value' in constraints:
                    violations = (df[col_name] > constraints['max_value']).sum()
                    if violations > 0:
                        errors.append(f"{col_name}: {violations} values above max ({constraints['max_value']})")
        
        if errors:
            logger.warning(f"Found {len(errors)} schema validation errors")
        else:
            logger.info("✓ Schema validation passed")
        
        return errors
    
    def validate_temporal_integrity(self, df: pd.DataFrame) -> List[str]:
        """
        Validate temporal relationships and date constraints.
        
        Args:
            df (pd.DataFrame): DataFrame to validate
            
        Returns:
            List[str]: List of temporal violations
        """
        errors = []
        logger.info("Validating temporal integrity...")
        
        if 'signup_time' not in df.columns or 'purchase_time' not in df.columns:
            errors.append("Missing required datetime columns for temporal validation")
            return errors
        
        # Check signup_time <= purchase_time
        violations = (df['signup_time'] > df['purchase_time']).sum()
        if violations > 0:
            errors.append(f"Temporal integrity violation: {violations} records where signup_time > purchase_time")
            # Get examples
            bad_rows = df[df['signup_time'] > df['purchase_time']].head(3)
            errors.append(f"Example violations: {bad_rows[['user_id', 'signup_time', 'purchase_time']].to_dict('records')}")
        
        # Check for future dates
        now = pd.Timestamp.now()
        future_signups = (df['signup_time'] > now).sum()
        future_purchases = (df['purchase_time'] > now).sum()
        
        if future_signups > 0:
            errors.append(f"Future dates found: {future_signups} signup_time values are in the future")
        if future_purchases > 0:
            errors.append(f"Future dates found: {future_purchases} purchase_time values are in the future")
        
        # Check for unreasonably old dates (before 2010)
        cutoff_date = pd.Timestamp('2010-01-01')
        old_signups = (df['signup_time'] < cutoff_date).sum()
        old_purchases = (df['purchase_time'] < cutoff_date).sum()
        
        if old_signups > 0:
            errors.append(f"Unreasonably old dates: {old_signups} signup_time values before 2010")
        if old_purchases > 0:
            errors.append(f"Unreasonably old dates: {old_purchases} purchase_time values before 2010")
        
        if not errors:
            logger.info("✓ Temporal integrity validation passed")
        else:
            logger.warning(f"Found {len(errors)} temporal integrity issues")
        
        return errors
    
    def validate_value_ranges(self, df: pd.DataFrame) -> List[str]:
        """
        Validate numeric value ranges and constraints.
        
        Args:
            df (pd.DataFrame): DataFrame to validate  
            
        Returns:
            List[str]: List of value range violations
        """
        errors = []
        logger.info("Validating value ranges...")
        
        # Check purchase_value > 0
        if 'purchase_value' in df.columns:
            non_positive = (df['purchase_value'] <= 0).sum()
            if non_positive > 0:
                errors.append(f"purchase_value: {non_positive} values are <= 0 (must be positive)")
            
            # Check for unreasonably high values
            max_reasonable = 100000.0
            too_high = (df['purchase_value'] > max_reasonable).sum()
            if too_high > 0:
                errors.append(f"purchase_value: {too_high} values exceed ${max_reasonable:,.0f}")
        
        # Check age ranges
        if 'age' in df.columns:
            too_young = (df['age'] < 13).sum()
            too_old = (df['age'] > 120).sum()
            if too_young > 0:
                errors.append(f"age: {too_young} values < 13 (unreasonably young)")
            if too_old > 0:
                errors.append(f"age: {too_old} values > 120 (unreasonably old)")
        
        # Check for negative values in numeric columns
        numeric_cols = df.select_dtypes(include=['number']).columns
        for col in numeric_cols:
            if col in ['age', 'purchase_value', 'user_id']:  # Columns that should be positive
                negative_count = (df[col] < 0).sum()
                if negative_count > 0:
                    errors.append(f"{col}: {negative_count} negative values found")
        
        if not errors:
            logger.info("✓ Value range validation passed")
        else:
            logger.warning(f"Found {len(errors)} value range violations")
        
        return errors
    
    def run_all_validations(self, df: pd.DataFrame) -> Tuple[bool, Dict]:
        """
        Run all validation checks and generate comprehensive report.
        
        Args:
            df (pd.DataFrame): DataFrame to validate
            
        Returns:
            Tuple[bool, Dict]: (passed, validation_report)
        """
        logger.info("="*60)
        logger.info("STARTING COMPREHENSIVE DATA VALIDATION")
        logger.info("="*60)
        
        all_errors = []
        
        # Run validations
        schema_errors = self.validate_schema(df)
        temporal_errors = self.validate_temporal_integrity(df)
        value_errors = self.validate_value_ranges(df)
        
        all_errors.extend(schema_errors)
        all_errors.extend(temporal_errors)
        all_errors.extend(value_errors)
        
        passed = len(all_errors) == 0
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'total_records': len(df),
            'validation_passed': passed,
            'total_errors': len(all_errors),
            'schema_errors': len(schema_errors),
            'temporal_errors': len(temporal_errors),
            'value_range_errors': len(value_errors),
            'errors': all_errors
        }
        
        logger.info("="*60)
        if passed:
            logger.info("✓ ALL VALIDATIONS PASSED")
        else:
            logger.error(f"✗ VALIDATION FAILED - {len(all_errors)} errors found")
        logger.info("="*60)
        
        return passed, report
    
    def save_report(self, report: Dict, output_path: str) -> None:
        """Save validation report to JSON file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        logger.info(f"Validation report saved to: {output_path}")


def main():
    """CLI entry point for data validation."""
    parser = argparse.ArgumentParser(description='Validate fraud detection data')
    parser.add_argument('--data', type=str, default='data/processed/fraud_data_latest.parquet')
    parser.add_argument('--schema', type=str, default='data/schema/fraud_schema.json')
    parser.add_argument('--report', type=str, default='data/processed/validation_report.json')
    args = parser.parse_args()
    
    try:
        # Load data
        logger.info(f"Loading data from: {args.data}")
        if args.data.endswith('.parquet'):
            df = pd.read_parquet(args.data)
        else:
            df = pd.read_csv(args.data)
        
        # Initialize validator
        validator = DataValidator(args.schema)
        
        # Run validations
        passed, report = validator.run_all_validations(df)
        
        # Save report
        validator.save_report(report, args.report)
        
        # Print summary
        print("\nVALIDATION SUMMARY:")
        print(f"  Passed: {passed}")
        print(f"  Total Errors: {report['total_errors']}")
        
        if not passed:
            print("\nErrors:")
            for error in report['errors'][:10]:  # Show first 10
                print(f"  - {error}")
            if len(report['errors']) > 10:
                print(f"  ... and {len(report['errors']) - 10} more")
        
        return 0 if passed else 1
        
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
