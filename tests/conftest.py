"""
Pytest configuration and shared fixtures for churn prediction tests.
"""

import pytest
import pandas as pd
import tempfile
from pathlib import Path


@pytest.fixture
def sample_valid_data():
    """
    Fixture providing a valid dataset with required columns and no nulls.
    Used for happy path testing.
    """
    return pd.DataFrame({
        'Tenure': [12, 24, 6, 36, 18],
        'MonthlyCharges': [65.5, 89.0, 29.99, 99.99, 45.0],
        'TotalCharges': [786.0, 2136.0, 180.0, 3599.64, 810.0],
        'Churn': [0, 1, 0, 1, 0]
    })


@pytest.fixture
def sample_data_with_nulls():
    """
    Fixture providing a dataset with null values in various rows.
    Enough rows so that after null removal, still meets MIN_ROWS_REQUIRED (2).
    Used for testing data cleaning functionality.
    """
    return pd.DataFrame({
        'Tenure': [12, None, 6, 36, 18, 15, 22, None, 30, 8],
        'MonthlyCharges': [65.5, 89.0, None, 99.99, 45.0, 55.5, 75.0, 82.0, 95.0, 35.0],
        'TotalCharges': [786.0, 2136.0, 180.0, None, 810.0, 832.5, 1650.0, 1804.0, 2850.0, 280.0],
        'Churn': [0, 1, 0, 1, None, 0, 1, 0, 1, 0]
    })


@pytest.fixture
def sample_large_dataset():
    """
    Fixture providing a larger dataset (1000 rows) for split testing.
    Used for verifying exact train-test split ratios.
    """
    import random
    random.seed(42)
    return pd.DataFrame({
        'Tenure': [random.randint(1, 72) for _ in range(1000)],
        'MonthlyCharges': [round(random.uniform(20, 120), 2) for _ in range(1000)],
        'TotalCharges': [round(random.uniform(100, 10000), 2) for _ in range(1000)],
        'Churn': [random.choice([0, 1]) for _ in range(1000)]
    })


@pytest.fixture
def temp_dir():
    """
    Fixture providing a temporary directory for test artifacts.
    Automatically cleaned up after test completion.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_csv_path(temp_dir, sample_valid_data):
    """
    Fixture providing a path to a temporary CSV file with valid data.
    """
    csv_path = temp_dir / 'sample.csv'
    sample_valid_data.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def sample_csv_with_nulls_path(temp_dir, sample_data_with_nulls):
    """
    Fixture providing a path to a temporary CSV file with null values.
    """
    csv_path = temp_dir / 'sample_with_nulls.csv'
    sample_data_with_nulls.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def large_csv_path(temp_dir, sample_large_dataset):
    """
    Fixture providing a path to a temporary CSV file with 1000 rows.
    """
    csv_path = temp_dir / 'large_sample.csv'
    sample_large_dataset.to_csv(csv_path, index=False)
    return csv_path
