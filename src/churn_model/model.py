"""
Model training and prediction module.

Handles train-test splitting, model training, and inference.
"""

import pandas as pd
import logging
from typing import Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from src.churn_model.constants import (
    TEST_SIZE, RANDOM_STATE, MODEL_RANDOM_STATE, MODEL_MAX_ITER,
    FEATURE_COLUMNS, TARGET_COLUMN
)

logger = logging.getLogger(__name__)


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training (80%) and test (20%) sets.
    
    T041-T042: Implements train-test split with no data leakage.
    Uses sklearn.model_selection.train_test_split with:
    - test_size=0.2 (20% test data)
    - random_state=42 (reproducible results)
    
    Args:
        df: Cleaned DataFrame with features and target
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
        
    Raises:
        ValueError: If DataFrame lacks required columns
    """
    # T043: Extract features and target
    if not all(col in df.columns for col in FEATURE_COLUMNS + [TARGET_COLUMN]):
        missing_cols = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
        raise ValueError(f"DataFrame missing required columns: {missing_cols}")
    
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    
    # T042: Use train_test_split with test_size=0.2, random_state=42
    # For small datasets, skip stratification to avoid sklearn errors
    stratify_y = y if len(df) >= 10 else None
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_y
    )
    
    # T047: Add logging for split metrics
    logger.info(
        f"Data split complete: "
        f"train_size={len(X_train)}, test_size={len(X_test)}, "
        f"feature_count={X_train.shape[1]}, "
        f"train_churn_rate={y_train.mean():.2%}, test_churn_rate={y_test.mean():.2%}"
    )
    
    return X_train, X_test, y_train, y_test


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
    """
    Train LogisticRegression model on training data.
    
    T044-T045: Implements model training with consistent hyperparameters.
    Uses sklearn.linear_model.LogisticRegression with:
    - random_state=42 (reproducible results)
    - max_iter=1000 (sufficient convergence for most datasets)
    
    Args:
        X_train: Training features
        y_train: Training target (binary: 0 or 1)
        
    Returns:
        Trained LogisticRegression model
    """
    # T045: Use LogisticRegression(random_state=42, max_iter=1000)
    model = LogisticRegression(random_state=MODEL_RANDOM_STATE, max_iter=MODEL_MAX_ITER)
    
    # Fit the model
    model.fit(X_train, y_train)
    
    # T048: Add logging for model training completion
    logger.info(
        f"Model training complete: "
        f"samples_trained={len(X_train)}, feature_count={X_train.shape[1]}, "
        f"model_type={type(model).__name__}, classes={list(model.classes_)}"
    )
    
    return model


def predict(model: LogisticRegression, X_test: pd.DataFrame) -> pd.Series:
    """
    Generate predictions on test set.
    
    T046: Implements inference using trained model.
    
    Args:
        model: Trained LogisticRegression model
        X_test: Test features
        
    Returns:
        Predictions as Series with binary values (0 or 1)
    """
    predictions = model.predict(X_test)
    
    # Convert to Series to maintain index alignment
    predictions_series = pd.Series(predictions, index=X_test.index, name='prediction')
    
    logger.info(f"Predictions generated for {len(predictions_series)} samples")
    
    return predictions_series

