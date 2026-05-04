"""
End-to-end ML pipeline orchestration.

Sequences all stages: load → validate → clean → split → train → serialize → evaluate.
Enforces constitutional data validation gate and provides CLI entry point.
"""

import logging
import argparse
import sys
from pathlib import Path
from typing import Dict, Any
import pandas as pd

from src.churn_model.data import load_csv, validate_schema, clean_data, get_cleaned_dataset
from src.churn_model.model import split_data, train_model, predict
from src.churn_model.serialization import save_model
from src.churn_model.evaluation import generate_report
from src.churn_model.errors import SchemaError, ValidationError, SerializationError

logger = logging.getLogger(__name__)


def run_pipeline(csv_path: str, output_dir: str) -> Dict[str, Any]:
    """
    Execute complete churn prediction pipeline end-to-end.
    
    T077-T083: Orchestrates all pipeline stages with error handling and logging.
    - Enforces constitutional data validation gate before training
    - Logs each stage completion (step N/6 format)
    - Handles errors gracefully with clear messages
    - Returns summary dict with model path, report, split metrics
    
    Pipeline sequence:
    1. Load CSV with schema validation
    2. Clean data with null removal (validation gate)
    3. Split data (80/20 train-test)
    4. Train LogisticRegression model
    5. Serialize model to .joblib
    6. Generate classification metrics report
    
    Args:
        csv_path: Path to input CSV file with customer data
        output_dir: Directory to save model and report files
        
    Returns:
        Dictionary with:
        {
            'model_path': str,           # Path to saved .joblib model
            'report': Dict,              # Classification metrics dict
            'train_size': int,           # Number of training samples
            'test_size': int,            # Number of test samples
            'features': list,            # Feature column names used
            'target_col': str            # Target column name
        }
        
    Raises:
        SchemaError: If CSV validation fails
        ValidationError: If data cleaning removes all rows (insufficient data)
        SerializationError: If model or report saving fails
        Exception: For unexpected pipeline stage failures
    """
    try:
        # [1/6] Load CSV
        logger.info("[1/6] Loading CSV data...")
        df = load_csv(csv_path)
        logger.info(f"[1/6] ✓ Loaded {len(df)} rows from {csv_path}")
        
        # [2/6] Validate schema (CONSTITUTIONAL DATA VALIDATION GATE)
        logger.info("[2/6] Validating data schema...")
        try:
            validate_schema(df)
            logger.info("[2/6] ✓ Schema validation passed")
        except SchemaError as e:
            logger.error(f"[2/6] ✗ Data validation gate FAILED - halting pipeline: {str(e)}")
            raise
        
        # [3/6] Clean data (null removal, constitutional requirement)
        logger.info("[3/6] Cleaning data (null removal)...")
        df_clean, rows_removed = clean_data(df)
        logger.info(f"[3/6] ✓ Cleaned {len(df_clean)} rows (removed {rows_removed} null rows)")
        
        # [4/6] Split data (80/20 with random_state=42)
        logger.info("[4/6] Splitting data (80/20 train-test)...")
        X_train, X_test, y_train, y_test = split_data(df_clean)
        logger.info(
            f"[4/6] ✓ Split complete: "
            f"train={len(X_train)} samples, test={len(X_test)} samples"
        )
        
        # [5/6] Train model
        logger.info("[5/6] Training LogisticRegression model...")
        model = train_model(X_train, y_train)
        logger.info(f"[5/6] ✓ Model training complete")
        
        # [6a/6] Generate predictions
        logger.info("[6/6] Generating predictions and evaluating...")
        y_pred = predict(model, X_test)
        
        # [6b/6] Serialize model
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        model_path = str(output_path / 'model.joblib')
        save_model(model, model_path)
        logger.info(f"[6/6] ✓ Model serialized to {model_path}")
        
        # [6c/6] Generate evaluation report
        report = generate_report(y_test, y_pred, output_dir)
        logger.info(f"[6/6] ✓ Evaluation complete - report saved to {output_dir}")
        
        # Prepare return summary
        result = {
            'model_path': model_path,
            'report': report,
            'train_size': len(X_train),
            'test_size': len(X_test),
            'features': list(X_train.columns),
            'target_col': 'Churn'
        }
        
        logger.info("Pipeline complete: ✓ All stages successful")
        return result
        
    except (SchemaError, ValidationError, SerializationError):
        # Expected validation/serialization errors - already logged
        raise
    except Exception as e:
        error_msg = f"Unexpected pipeline error: {str(e)}"
        logger.error(error_msg)
        raise


def main():
    """
    CLI entry point for churn prediction pipeline.
    
    T082: Provides command-line interface with argparse.
    
    Usage:
        python -m src.churn_model.pipeline --csv_path data.csv --output_dir ./output
    """
    parser = argparse.ArgumentParser(
        description='Churn Prediction ML Pipeline'
    )
    parser.add_argument(
        '--csv_path',
        required=True,
        help='Path to input CSV file with customer data'
    )
    parser.add_argument(
        '--output_dir',
        required=True,
        help='Directory to save model and report files'
    )
    
    args = parser.parse_args()
    
    try:
        result = run_pipeline(args.csv_path, args.output_dir)
        print(f"\n✓ Pipeline successful!")
        print(f"  Model saved to: {result['model_path']}")
        print(f"  Report saved to: {args.output_dir}")
        print(f"  Train/Test split: {result['train_size']}/{result['test_size']}")
        return 0
    except Exception as e:
        print(f"\n✗ Pipeline failed: {str(e)}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
