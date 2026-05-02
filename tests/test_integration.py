"""
Integration tests for end-to-end workflows.

Tests complete workflows across multiple modules.
"""

import pytest
import pandas as pd
from pathlib import Path
from src.churn_model.data import load_csv, validate_schema, clean_data, get_cleaned_dataset


class TestLoadValidateWorkflow:
    """
    T018: Integration test for full CSV load-validate cycle.
    
    Complete workflow: load CSV → validate schema → return data
    """
    
    def test_load_validate_workflow(self, sample_csv_path):
        """
        Given: Valid CSV file path
        When: Load CSV and validate schema
        Then: Return validated DataFrame
        """
        # Load the CSV
        df = load_csv(str(sample_csv_path))
        
        # Validate schema
        is_valid = validate_schema(df)
        
        # Both should succeed
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert is_valid is True or is_valid is None
    
    def test_load_validate_with_bad_schema(self, temp_dir):
        """
        Given: CSV with missing required columns
        When: Try to load and validate
        Then: Workflow should fail at validation step
        """
        from src.churn_model.errors import SchemaError
        
        # Create bad CSV
        bad_csv = temp_dir / 'bad.csv'
        df = pd.DataFrame({'Tenure': [1, 2, 3]})
        df.to_csv(bad_csv, index=False)
        
        # Workflow should fail
        with pytest.raises(SchemaError):
            df_loaded = load_csv(str(bad_csv))
            validate_schema(df_loaded)


class TestLoadCleanValidateWorkflow:
    """
    T029: Integration test for load-clean-validate workflow.
    
    Complete workflow: load CSV → validate → clean → validate remaining data
    """
    
    def test_load_clean_validate_workflow(self, sample_csv_with_nulls_path):
        """
        Given: CSV file with null values
        When: Execute load → clean → validate pipeline
        Then: Return cleaned DataFrame with logging
        """
        # Load with nulls
        df = load_csv(str(sample_csv_with_nulls_path))
        
        # Validate initial schema
        validate_schema(df)
        
        # Clean data
        df_clean, removed_count = clean_data(df)
        
        # Verify results
        assert len(df_clean) < len(df)
        assert removed_count > 0
        assert not df_clean[['Tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']].isnull().any().any()
    
    def test_get_cleaned_dataset_integration(self, sample_csv_with_nulls_path):
        """
        T034: Wrapper function that chains load and clean operations.
        
        Given: CSV file path with data containing nulls
        When: get_cleaned_dataset() is called
        Then: Returns cleaned DataFrame ready for model training
        """
        df_clean = get_cleaned_dataset(str(sample_csv_with_nulls_path))
        
        # Verify result
        assert isinstance(df_clean, pd.DataFrame)
        assert len(df_clean) > 0
        assert not df_clean[['Tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']].isnull().any().any()
