"""
Data loading, validation, and cleaning module.

Handles CSV input, schema validation, and data quality checks.
Enforces the constitutional data validation gate.
"""

import pandas as pd
import logging
from pathlib import Path
from typing import Tuple

from .constants import REQUIRED_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN, MIN_ROWS_REQUIRED
from .errors import SchemaError, ValidationError

logger = logging.getLogger(__name__)


def load_csv(filepath: str) -> pd.DataFrame:
    """
    Load CSV file into a pandas DataFrame with type coercion.
    
    T019: Load CSV and validate schema.
    T021: Apply type coercion for numeric columns.
    T023: Log file loading status.
    
    Args:
        filepath: Path to CSV file
        
    Returns:
        Loaded DataFrame with coerced types
        
    Raises:
        SchemaError: If required columns are missing
    """
    logger.info(f"Loading CSV from: {filepath}")
    
    try:
        # Load CSV without type coercion first (to handle nulls)
        df = pd.read_csv(filepath)
        logger.info(f"CSV loaded successfully: {len(df)} rows")
        
        # Validate schema
        validate_schema(df)
        logger.info("Schema validation passed")
        
        # T021: Type coercion - use nullable integer types for safety
        try:
            df['Tenure'] = pd.to_numeric(df['Tenure'], errors='coerce').astype('Int64')
            df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges'], errors='coerce').astype('float64')
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').astype('float64')
            df['Churn'] = pd.to_numeric(df['Churn'], errors='coerce').astype('Int64')
        except Exception as e:
            logger.error(f"Type coercion failed: {str(e)}")
            # If coercion fails, return with original types and let validation handle it
            pass
        
        logger.info(f"Type coercion applied: {df.dtypes.to_dict()}")
        
        return df
    except FileNotFoundError as e:
        logger.error(f"CSV file not found: {filepath}")
        raise
    except Exception as e:
        logger.error(f"Error loading CSV: {str(e)}")
        raise


def validate_schema(df: pd.DataFrame) -> bool:
    """
    Validate DataFrame schema against required columns.
    
    T020: Check for all required columns (Tenure, MonthlyCharges, TotalCharges, Churn).
    T022: Provide clear error messages with column names.
    
    Args:
        df: DataFrame to validate
        
    Returns:
        True if valid, raises exception otherwise
        
    Raises:
        SchemaError: If required columns are missing
    """
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    
    if missing_columns:
        error_msg = (
            f"Missing required columns: {missing_columns}. "
            f"Required columns: {REQUIRED_COLUMNS}"
        )
        logger.error(error_msg)
        raise SchemaError(error_msg)
    
    logger.info("Schema validation passed - all required columns present")
    return True


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Remove rows containing null values from DataFrame.
    
    T030: Remove rows with any null values in required columns.
    T031: Use pandas.dropna() for null removal.
    T032: Log removal count.
    T033: Raise error if all rows removed.
    
    Args:
        df: DataFrame to clean
        
    Returns:
        Tuple of (cleaned DataFrame, number of rows removed)
        
    Raises:
        ValidationError: If all rows are removed or insufficient data remains
    """
    initial_rows = len(df)
    
    # Remove rows with any null values in required columns
    df_clean = df.dropna(subset=REQUIRED_COLUMNS)
    
    rows_removed = initial_rows - len(df_clean)
    
    logger.info(f"Data cleaning: removed {rows_removed} rows with null values")
    
    # T033: Validation gate - ensure we have sufficient data
    if len(df_clean) == 0:
        error_msg = (
            f"All rows removed during cleaning. "
            f"No valid data remains (started with {initial_rows} rows)."
        )
        logger.error(error_msg)
        raise ValidationError(error_msg)
    
    if len(df_clean) < MIN_ROWS_REQUIRED:
        error_msg = (
            f"Insufficient data after cleaning: {len(df_clean)} rows remaining. "
            f"Minimum required: {MIN_ROWS_REQUIRED}"
        )
        logger.error(error_msg)
        raise ValidationError(error_msg)
    
    logger.info(
        f"Data cleaning complete: {len(df_clean)} valid rows remaining "
        f"({rows_removed} removed)"
    )
    
    return df_clean, rows_removed


def get_cleaned_dataset(filepath: str) -> pd.DataFrame:
    """
    Load CSV and apply full cleaning pipeline.
    
    T034: Wrapper that chains load_csv() and clean_data().
    
    Args:
        filepath: Path to CSV file
        
    Returns:
        Cleaned DataFrame
        
    Raises:
        SchemaError: If schema validation fails
        ValidationError: If data cleaning fails
    """
    logger.info(f"Starting full pipeline: load and clean")
    
    # Load CSV
    df = load_csv(filepath)
    
    # Clean data
    df_clean, removed_count = clean_data(df)
    
    logger.info(f"Pipeline complete: {len(df_clean)} rows ready for training")
    
    return df_clean
