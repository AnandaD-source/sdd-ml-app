"""
Configuration constants for the churn prediction pipeline.

Defines required columns, model parameters, and other configuration values.
"""

# Required CSV columns
REQUIRED_COLUMNS = ['Tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']

# Feature columns (excluding target)
FEATURE_COLUMNS = ['Tenure', 'MonthlyCharges', 'TotalCharges']

# Target column
TARGET_COLUMN = 'Churn'

# Train-test split parameters
TEST_SIZE = 0.2
TRAIN_SIZE = 0.8
RANDOM_STATE = 42

# Model parameters
MODEL_RANDOM_STATE = 42
MODEL_MAX_ITER = 1000

# Data validation - minimum rows for model training (smaller for testing, scaled in production)
MIN_ROWS_REQUIRED = 2
