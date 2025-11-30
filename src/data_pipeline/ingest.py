"""
Data Ingestion Module for Fraud Detection System

This module handles loading raw transaction data, processing it,
and saving in various formats for downstream analysis.

Author: Fraud Detection Team
Date: 2025-11-29
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, Optional
import pandas as pd
from tqdm import tqdm
import sys

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class DataIngester:
    """
    Handles data ingestion from raw CSV files and exports to various formats.
    
    Attributes:
        file_path (str): Path to input data file
        data (pd.DataFrame): Loaded DataFrame
    """
    
    def __init__(self):
        """Initialize DataIngester."""
        self.data: Optional[pd.DataFrame] = None
        logger.info("DataIngester initialized")
    
    def load_raw_data(self, file_path: str) -> pd.DataFrame:
        """
        Load raw data from CSV file with proper parsing and validation.
        
        Args:
            file_path (str): Path to the CSV file
            
        Returns:
            pd.DataFrame: Loaded and parsed DataFrame
            
        Raises:
            FileNotFoundError: If file doesn't exist
            pd.errors.ParserError: If CSV parsing fails
        """
        logger.info(f"Loading data from: {file_path}")
        
        # Check if file exists
        if not Path(file_path).exists():
            logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        try:
            # Load with progress bar
            with tqdm(total=1, desc="Reading CSV") as pbar:
                # Parse datetime columns
                df = pd.read_csv(
                    file_path,
                    parse_dates=['signup_time', 'purchase_time'],
                    encoding='utf-8'
                )
                pbar.update(1)
            
            # Log basic info
            row_count = len(df)
            memory_usage = df.memory_usage(deep=True).sum() / 1024**2  # MB
            
            logger.info(f"Successfully loaded {row_count:,} rows")
            logger.info(f"Memory usage: {memory_usage:.2f} MB")
            logger.info(f"Columns: {list(df.columns)}")
            
            # Store in instance
            self.data = df
            
            return df
            
        except pd.errors.ParserError as e:
            logger.error(f"Failed to parse CSV: {e}")
            raise
        except UnicodeDecodeError as e:
            logger.error(f"Encoding error: {e}")
            logger.info("Retrying with 'latin1' encoding...")
            df = pd.read_csv(
                file_path,
                parse_dates=['signup_time', 'purchase_time'],
                encoding='latin1'
            )
            self.data = df
            return df
        except Exception as e:
            logger.error(f"Unexpected error loading data: {e}")
            raise
    
    def save_processed_data(
        self, 
        df: pd.DataFrame, 
        output_path: str, 
        format: str = 'parquet'
    ) -> None:
        """
        Save processed DataFrame to disk in specified format.
        
        Args:
            df (pd.DataFrame): DataFrame to save
            output_path (str): Output file path
            format (str): Output format ('parquet' or 'csv')
            
        Raises:
            ValueError: If format is not supported
        """
        logger.info(f"Saving data to: {output_path} (format: {format})")
        
        # Create output directory if it doesn't exist
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            if format.lower() == 'parquet':
                with tqdm(total=1, desc="Saving parquet") as pbar:
                    df.to_parquet(output_path, index=False, compression='snappy')
                    pbar.update(1)
                    
            elif format.lower() == 'csv':
                with tqdm(total=1, desc="Saving CSV") as pbar:
                    df.to_csv(output_path, index=False)
                    pbar.update(1)
                    
            else:
                raise ValueError(f"Unsupported format: {format}. Use 'parquet' or 'csv'")
            
            # Get file size
            file_size = Path(output_path).stat().st_size / 1024**2  # MB
            logger.info(f"Successfully saved to {output_path}")
            logger.info(f"File size: {file_size:.2f} MB")
            
        except Exception as e:
            logger.error(f"Failed to save data: {e}")
            raise
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        Generate comprehensive summary statistics for the dataset.
        
        Args:
            df (pd.DataFrame): DataFrame to summarize
            
        Returns:
            dict: Summary statistics including counts, dtypes, and fraud ratio
        """
        logger.info("Generating data summary...")
        
        # Calculate fraud ratio
        if 'class' in df.columns:
            fraud_count = df['class'].sum()
            total_count = len(df)
            fraud_ratio = fraud_count / total_count if total_count > 0 else 0
        else:
            fraud_count = None
            fraud_ratio = None
        
        summary = {
            'row_count': len(df),
            'column_count': len(df.columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
            'columns': list(df.columns),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'fraud_count': int(fraud_count) if fraud_count is not None else None,
            'legitimate_count': int(total_count - fraud_count) if fraud_count is not None else None,
            'fraud_ratio': float(fraud_ratio) if fraud_ratio is not None else None,
            'missing_values': df.isnull().sum().to_dict(),
            'duplicate_rows': int(df.duplicated().sum())
        }
        
        return summary
    
    def print_summary(self, summary: Dict) -> None:
        """
        Print formatted summary to console.
        
        Args:
            summary (dict): Summary dictionary from get_data_summary()
        """
        print("\n" + "="*60)
        print("DATA SUMMARY")
        print("="*60)
        print(f"Rows: {summary['row_count']:,}")
        print(f"Columns: {summary['column_count']}")
        print(f"Memory Usage: {summary['memory_usage_mb']:.2f} MB")
        print(f"\nColumn Names: {', '.join(summary['columns'])}")
        
        if summary['fraud_ratio'] is not None:
            print(f"\nTarget Distribution:")
            print(f"  Legitimate: {summary['legitimate_count']:,} ({(1-summary['fraud_ratio'])*100:.2f}%)")
            print(f"  Fraudulent: {summary['fraud_count']:,} ({summary['fraud_ratio']*100:.2f}%)")
        
        # Check for missing values
        missing_cols = {k: v for k, v in summary['missing_values'].items() if v > 0}
        if missing_cols:
            print(f"\nMissing Values:")
            for col, count in missing_cols.items():
                print(f"  {col}: {count}")
        else:
            print(f"\nMissing Values: None ✓")
        
        print(f"\nDuplicate Rows: {summary['duplicate_rows']}")
        print("="*60 + "\n")


def main():
    """
    Main CLI entry point for data ingestion.
    """
    parser = argparse.ArgumentParser(
        description='Ingest and process fraud detection data',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--input',
        type=str,
        default='data/raw/Fraud_Data.csv',
        help='Path to input CSV file'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='data/processed/fraud_data_latest.parquet',
        help='Path to output file'
    )
    
    parser.add_argument(
        '--format',
        type=str,
        default='parquet',
        choices=['parquet', 'csv'],
        help='Output format'
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize ingester
        ingester = DataIngester()
        
        # Load data
        df = ingester.load_raw_data(args.input)
        
        # Get and print summary
        summary = ingester.get_data_summary(df)
        ingester.print_summary(summary)
        
        # Save processed data
        ingester.save_processed_data(df, args.output, args.format)
        
        logger.info("✓ Data ingestion completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"✗ Data ingestion failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
