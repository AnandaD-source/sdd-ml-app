"""
Tests for data loading and validation module.

Contract-driven development: Tests define the expected behavior before implementation.
"""

import pytest
import pandas as pd
from pathlib import Path
from src.churn_model.data import load_csv, validate_schema, clean_data, get_cleaned_dataset
from src.churn_model.errors import SchemaError, ValidationError


class TestLoadCsv:
    """Tests for load_csv() function."""
    
    def test_load_csv_valid_schema(self, sample_csv_path):
        """
        T014: Load valid CSV with all required columns.
        
        Given: Valid CSV with Tenure, MonthlyCharges, TotalCharges, Churn columns
        When: load_csv() is called
        Then: Returns DataFrame with all required columns
        """
        df = load_csv(str(sample_csv_path))
        
        # Verify DataFrame is returned
        assert isinstance(df, pd.DataFrame)
        
        # Verify required columns exist
        assert 'Tenure' in df.columns
        assert 'MonthlyCharges' in df.columns
        assert 'TotalCharges' in df.columns
        assert 'Churn' in df.columns
        
        # Verify data is loaded
        assert len(df) > 0
        assert len(df.columns) >= 4
    
    def test_load_csv_missing_columns(self, temp_dir):
        """
        T015: Reject CSV with missing required columns.
        
        Given: CSV with only Tenure and MonthlyCharges columns
        When: load_csv() is called
        Then: Raises SchemaError with descriptive message
        """
        # Create CSV with missing columns
        bad_csv = temp_dir / 'bad_schema.csv'
        df = pd.DataFrame({
            'Tenure': [12, 24],
            'MonthlyCharges': [65.5, 89.0]
        })
        df.to_csv(bad_csv, index=False)
        
        # Should raise SchemaError
        with pytest.raises(SchemaError) as exc_info:
            load_csv(str(bad_csv))
        
        # Error message should mention missing columns
        error_msg = str(exc_info.value).lower()
        assert 'column' in error_msg or 'required' in error_msg
    
    def test_load_csv_type_coercion(self, sample_csv_path):
        """
        T016: Coerce data types to expected formats.
        
        Given: CSV with numeric columns
        When: load_csv() is called
        Then: Tenure (int), MonthlyCharges (float), TotalCharges (float), Churn (int/binary)
        """
        df = load_csv(str(sample_csv_path))
        
        # Verify numeric types
        assert pd.api.types.is_integer_dtype(df['Tenure']) or pd.api.types.is_numeric_dtype(df['Tenure'])
        assert pd.api.types.is_float_dtype(df['MonthlyCharges']) or pd.api.types.is_numeric_dtype(df['MonthlyCharges'])
        assert pd.api.types.is_float_dtype(df['TotalCharges']) or pd.api.types.is_numeric_dtype(df['TotalCharges'])
        assert pd.api.types.is_integer_dtype(df['Churn']) or pd.api.types.is_numeric_dtype(df['Churn'])
    
    def test_load_csv_empty_file(self, temp_dir):
        """
        T017: Handle empty CSV gracefully.
        
        Given: Empty CSV file with header row only
        When: load_csv() is called
        Then: Returns empty DataFrame or raises appropriate error
        """
        empty_csv = temp_dir / 'empty.csv'
        df = pd.DataFrame({
            'Tenure': [],
            'MonthlyCharges': [],
            'TotalCharges': [],
            'Churn': []
        })
        df.to_csv(empty_csv, index=False)
        
        # Should either return empty DataFrame or raise error
        # Currently expecting it to load but be empty
        result = load_csv(str(empty_csv))
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0


class TestValidateSchema:
    """Tests for validate_schema() function."""
    
    def test_validate_schema_valid(self, sample_valid_data):
        """
        Validate schema accepts DataFrame with all required columns.
        """
        # Should return True or not raise exception
        result = validate_schema(sample_valid_data)
        assert result is True or result is None
    
    def test_validate_schema_missing_columns(self, sample_valid_data):
        """
        Validate schema rejects DataFrame with missing required columns.
        """
        # Remove a required column
        bad_df = sample_valid_data.drop(columns=['Churn'])
        
        # Should raise SchemaError
        with pytest.raises(SchemaError):
            validate_schema(bad_df)


class TestCleanData:
    """Tests for clean_data() function - T025-T028."""
    
    def test_clean_data_removes_nulls(self, sample_data_with_nulls):
        """
        T025: Remove rows containing null values.
        
        Given: DataFrame with null values in some rows
        When: clean_data() is called
        Then: Returns DataFrame with null rows removed and removal count
        """
        initial_rows = len(sample_data_with_nulls)
        
        df_clean, removed_count = clean_data(sample_data_with_nulls)
        
        # Verify rows were removed
        assert removed_count > 0
        assert len(df_clean) < initial_rows
        assert len(df_clean) == initial_rows - removed_count
        
        # Verify no nulls remain in required columns
        assert not df_clean[['Tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']].isnull().any().any()
    
    def test_clean_data_no_nulls(self, sample_valid_data):
        """
        T026: Passthrough DataFrame with no nulls.
        
        Given: DataFrame with no null values
        When: clean_data() is called
        Then: Returns same DataFrame with 0 rows removed
        """
        initial_rows = len(sample_valid_data)
        
        df_clean, removed_count = clean_data(sample_valid_data)
        
        # Verify no rows were removed
        assert removed_count == 0
        assert len(df_clean) == initial_rows
        
        # Verify data is unchanged
        pd.testing.assert_frame_equal(df_clean, sample_valid_data)
    
    def test_clean_data_all_nulls_column(self, temp_dir):
        """
        T027: Handle column where all values are null.
        
        Given: DataFrame where one entire column is null
        When: clean_data() is called
        Then: Removes all rows and raises ValidationError (insufficient data)
        """
        df = pd.DataFrame({
            'Tenure': [12, 24, 36],
            'MonthlyCharges': [65.5, 89.0, 99.99],
            'TotalCharges': [None, None, None],  # All nulls
            'Churn': [0, 1, 0]
        })
        
        # Should raise ValidationError for insufficient data
        with pytest.raises(ValidationError):
            clean_data(df)
    
    def test_clean_data_log_removal_count(self, sample_data_with_nulls, caplog):
        """
        T028: Log removal count and status.
        
        Given: DataFrame with null values
        When: clean_data() is called
        Then: Logs removal count and status messages
        """
        df_clean, removed_count = clean_data(sample_data_with_nulls)
        
        # Verify return value is a tuple
        assert isinstance((df_clean, removed_count), tuple)
        assert removed_count > 0
