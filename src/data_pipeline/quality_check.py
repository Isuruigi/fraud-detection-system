"""
Data Quality Check Module for Fraud Detection System

Performs comprehensive data quality analysis including missing values,
duplicates, outliers, and target distribution analysis.

Author: Fraud Detection Team
Date: 2025-11-29
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Set plotting style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)


class DataQualityChecker:
    """Performs comprehensive data quality analysis."""
    
    def __init__(self):
        """Initialize quality checker."""
        self.quality_report = {}
        logger.info("DataQualityChecker initialized")
    
    def check_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate missing value statistics per column.
        
        Args:
            df (pd.DataFrame): DataFrame to analyze
            
        Returns:
            pd.DataFrame: Missing value summary with columns: column_name, missing_count, missing_pct, flag
        """
        logger.info("Checking for missing values...")
        
        missing_data = []
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            flag = 'WARNING' if missing_pct > 5 else 'OK'
            
            missing_data.append({
                'column_name': col,
                'missing_count': int(missing_count),
                'missing_pct': round(missing_pct, 2),
                'flag': flag
            })
        
        missing_df = pd.DataFrame(missing_data).sort_values('missing_pct', ascending=False)
        
        total_missing_cols = (missing_df['missing_count'] > 0).sum()
        logger.info(f"Found {total_missing_cols} columns with missing values")
        
        return missing_df
    
    def check_duplicates(self, df: pd.DataFrame) -> Dict:
        """
        Check for duplicate rows and conflicting targets.
        
        Args:
            df (pd.DataFrame): DataFrame to analyze
            
        Returns:
            dict: Duplicate statistics and examples
        """
        logger.info("Checking for duplicate records...")
        
        # Check full row duplicates
        duplicate_rows = df.duplicated().sum()
        duplicate_pct = (duplicate_rows / len(df)) * 100
        
        # Check for duplicate user_ids with different targets
        if 'user_id' in df.columns and 'class' in df.columns:
            user_target_conflicts = df.groupby('user_id')['class'].nunique()
            conflicting_users = (user_target_conflicts > 1).sum()
        else:
            conflicting_users = 0
        
        # Get example duplicates
        if duplicate_rows > 0:
            dup_examples = df[df.duplicated(keep=False)].head(5).to_dict('records')
        else:
            dup_examples = []
        
        result = {
            'duplicate_rows': int(duplicate_rows),
            'duplicate_pct': round(duplicate_pct, 2),
            'conflicting_users': int(conflicting_users),
            'examples': dup_examples
        }
        
        logger.info(f"Found {duplicate_rows} duplicate rows ({duplicate_pct:.2f}%)")
        if conflicting_users > 0:
            logger.warning(f"Found {conflicting_users} users with conflicting targets!")
        
        return result
    
    def analyze_target_distribution(self, df: pd.DataFrame, target_col: str = 'class') -> Dict:
        """
        Analyze target variable distribution.
        
        Args:
            df (pd.DataFrame): DataFrame to analyze
            target_col (str): Name of target column
            
        Returns:
            dict: Target distribution statistics
        """
        logger.info(f"Analyzing target distribution for '{target_col}'...")
        
        if target_col not in df.columns:
            logger.error(f"Target column '{target_col}' not found")
            return {}
        
        value_counts = df[target_col].value_counts()
        total = len(df)
        
        fraud_count = value_counts.get(1, 0)
        legit_count = value_counts.get(0, 0)
        fraud_ratio = fraud_count / total if total > 0 else 0
        
        # Check if ratio is in expected range (5-15%)
        expected_min, expected_max = 0.05, 0.15
        in_expected_range = expected_min <= fraud_ratio <= expected_max
        
        result = {
            'total_records': int(total),
            'fraud_count': int(fraud_count),
            'legitimate_count': int(legit_count),
            'fraud_ratio': round(fraud_ratio, 4),
            'fraud_percentage': round(fraud_ratio * 100, 2),
            'in_expected_range': in_expected_range,
            'expected_range': f'{expected_min*100:.0f}%-{expected_max*100:.0f}%'
        }
        
        logger.info(f"Fraud ratio: {result['fraud_percentage']:.2f}% " +
                   f"({'✓' if in_expected_range else '⚠'} expected range)")
        
        return result
    
    def detect_outliers(self, df: pd.DataFrame, numeric_cols: List[str] = None) -> Dict:
        """
        Detect outliers using IQR method.
        
        Args:
            df (pd.DataFrame): DataFrame to analyze
            numeric_cols (List[str]): Numeric columns to check (None = all numeric)
            
        Returns:
            dict: Outlier counts and percentages per column
        """
        logger.info("Detecting outliers using IQR method...")
        
        if numeric_cols is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        outliers_data = {}
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            outlier_count = outlier_mask.sum()
            outlier_pct = (outlier_count / len(df)) * 100
            
            outliers_data[col] = {
                'outlier_count': int(outlier_count),
                'outlier_pct': round(outlier_pct, 2),
                'lower_bound': float(lower_bound),
                'upper_bound': float(upper_bound),
                'Q1': float(Q1),
                'Q3': float(Q3)
            }
        
        logger.info(f"Outlier detection complete for {len(numeric_cols)} numeric columns")
        
        return outliers_data
    
    def analyze_cardinality(self, df: pd.DataFrame, categorical_cols: List[str] = None) -> pd.DataFrame:
        """
        Analyze cardinality (unique value counts) for categorical columns.
        
        Args:
            df (pd.DataFrame): DataFrame to analyze
            categorical_cols (List[str]): Categorical columns to check (None = auto-detect)
            
        Returns:
            pd.DataFrame: Cardinality summary sorted by ratio
         """
        logger.info("Analyzing cardinality for categorical columns...")
        
        if categorical_cols is None:
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        cardinality_data = []
        
        for col in categorical_cols:
            unique_count = df[col].nunique()
            total_count = len(df)
            cardinality_ratio = unique_count / total_count if total_count > 0 else 0
            
            cardinality_data.append({
                'column_name': col,
                'unique_values': unique_count,
                'total_values': total_count,
                'cardinality_ratio': round(cardinality_ratio, 4)
            })
        
        cardinality_df = pd.DataFrame(cardinality_data).sort_values('cardinality_ratio', ascending=False)
        
        logger.info(f"Cardinality analysis complete for {len(categorical_cols)} columns")
        
        return cardinality_df
    
    def generate_quality_report(self, df: pd.DataFrame) -> Dict:
        """
        Generate comprehensive data quality report.
        
        Args:
            df (pd.DataFrame): DataFrame to analyze
            
        Returns:
            dict: Complete quality report
        """
        logger.info("="*60)
        logger.info("GENERATING COMPREHENSIVE DATA QUALITY REPORT")
        logger.info("="*60)
        
        # Run all quality checks
        missing_df = self.check_missing_values(df)
        duplicates_info = self.check_duplicates(df)
        target_dist = self.analyze_target_distribution(df)
        outliers_info = self.detect_outliers(df, ['purchase_value', 'age'])
        cardinality_df = self.analyze_cardinality(df)
        
        # Determine overall status
        checks_passed = {
            'no_high_missing': bool((missing_df['missing_pct'] > 5).sum() == 0),
            'low_duplicates': bool(duplicates_info['duplicate_pct'] < 1.0),
            'no_conflicts': bool(duplicates_info['conflicting_users'] == 0),
            'target_in_range': bool(target_dist.get('in_expected_range', False))
        }
        
        overall_pass = all(checks_passed.values())
        
        report = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'dataset_info': {
                'total_records': len(df),
                'total_columns': len(df.columns),
                'memory_usage_mb': round(df.memory_usage(deep=True).sum() / 1024**2, 2)
            },
            'missing_values': missing_df.to_dict('records'),
            'duplicates': duplicates_info,
            'target_distribution': target_dist,
            'outliers': outliers_info,
            'cardinality': cardinality_df.to_dict('records'),
            'quality_checks': checks_passed,
            'overall_status': 'PASS' if overall_pass else 'FAIL'
        }
        
        self.quality_report = report
        
        logger.info("="*60)
        logger.info(f"Overall Quality Status: {report['overall_status']}")
        logger.info("="*60)
        
        return report
    
    def create_visualizations(self, df: pd.DataFrame, output_dir: str = 'artifacts/evaluation') -> None:
        """
        Create and save data quality visualizations.
        
        Args:
            df (pd.DataFrame): DataFrame to visualize
            output_dir (str): Directory to save plots
        """
        logger.info("Creating quality visualizations...")
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # 1. Missing values plot
        missing_df = self.check_missing_values(df)
        missing_df = missing_df[missing_df['missing_count'] > 0]
        
        if len(missing_df) > 0:
            plt.figure(figsize=(10, 6))
            plt.barh(missing_df['column_name'], missing_df['missing_pct'])
            plt.xlabel('Missing %')
            plt.title('Missing Values by Column')
            plt.tight_layout()
            plt.savefig(f'{output_dir}/missing_values.png', dpi=100)
            plt.close()
            logger.info(f"Saved: {output_dir}/missing_values.png")
        
        # 2. Target distribution plot
        if 'class' in df.columns:
            plt.figure(figsize=(8, 6))
            value_counts = df['class'].value_counts()
            labels = ['Legitimate', 'Fraud']
            plt.pie(value_counts, labels=labels, autopct='%1.1f%%', startangle=90)
            plt.title('Target Distribution (Fraud vs Legitimate)')
            plt.tight_layout()
            plt.savefig(f'{output_dir}/target_distribution.png', dpi=100)
            plt.close()
            logger.info(f"Saved: {output_dir}/target_distribution.png")
        
        # 3. Purchase value distribution
        if 'purchase_value' in df.columns:
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.hist(df['purchase_value'], bins=50, edgecolor='black')
            plt.xlabel('Purchase Value')
            plt.ylabel('Frequency')
            plt.title('Purchase Value Distribution')
            
            plt.subplot(1, 2, 2)
            plt.hist(np.log1p(df['purchase_value']), bins=50, edgecolor='black', color='orange')
            plt.xlabel('Log(Purchase Value + 1)')
            plt.ylabel('Frequency')
            plt.title('Purchase Value Distribution (Log Scale)')
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/purchase_value_distribution.png', dpi=100)
            plt.close()
            logger.info(f"Saved: {output_dir}/purchase_value_distribution.png")
        
        logger.info("✓ Visualization creation complete")
    
    def save_report(self, output_path: str) -> None:
        """Save quality report to JSON file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Custom JSON encoder to handle numpy types
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.integer, np.floating)):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                elif isinstance(obj, pd.Timestamp):
                    return obj.isoformat()
                return super().default(obj)
        
        with open(output_path, 'w') as f:
            json.dump(self.quality_report, f, indent=2, cls=NumpyEncoder)
        logger.info(f"Quality report saved to: {output_path}")
    
    def print_summary(self) -> None:
        """Print formatted quality report summary."""
        if not self.quality_report:
            print("No quality report generated yet")
            return
        
        report = self.quality_report
        
        print("\n" + "="*60)
        print("DATA QUALITY SUMMARY")
        print("="*60)
        print(f"Total Records: {report['dataset_info']['total_records']:,}")
        print(f"Total Columns: {report['dataset_info']['total_columns']}")
        print(f"Memory Usage: {report['dataset_info']['memory_usage_mb']:.2f} MB")
        
        print(f"\n{'=' * 60}")
        print("QUALITY CHECKS")
        print(f"{'=' * 60}")
        for check, passed in report['quality_checks'].items():
            status = '✓' if passed else '✗'
            print(f"{status} {check}: {'PASS' if passed else 'FAIL'}")
        
        print(f"\nTarget Distribution:")
        td = report['target_distribution']
        print(f"  Legitimate: {td['legitimate_count']:,} ({100-td['fraud_percentage']:.2f}%)")
        print(f"  Fraud: {td['fraud_count']:,} ({td['fraud_percentage']:.2f}%)")
        
        print(f"\nOverall Status: {report['overall_status']}")
        print("="*60 + "\n")


def main():
    """CLI entry point for quality checking."""
    parser = argparse.ArgumentParser(description='Perform data quality checks')
    parser.add_argument('--data', type=str, default='data/processed/fraud_data_latest.parquet')
    parser.add_argument('--report', type=str, default='data/processed/quality_report.json')
    parser.add_argument('--plots-dir', type=str, default='artifacts/evaluation')
    args = parser.parse_args()
    
    try:
        # Load data
        logger.info(f"Loading data from: {args.data}")
        if args.data.endswith('.parquet'):
            df = pd.read_parquet(args.data)
        else:
            df = pd.read_csv(args.data)
        
        # Initialize checker
        checker = DataQualityChecker()
        
        # Generate report
        report = checker.generate_quality_report(df)
        
        # Create visualizations
        checker.create_visualizations(df, args.plots_dir)
        
        # Save report
        checker.save_report(args.report)
        
        # Print summary
        checker.print_summary()
        
        return 0 if report['overall_status'] == 'PASS' else 1
        
    except Exception as e:
        logger.error(f"Quality check failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
