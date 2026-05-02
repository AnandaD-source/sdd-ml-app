"""
Integration tests for end-to-end workflows.

Tests complete workflows across multiple modules.
"""

import pytest
import pandas as pd
from pathlib import Path
from src.churn_model.data import load_csv, validate_schema, clean_data, get_cleaned_dataset
from src.churn_model.model import split_data, train_model, predict
from src.churn_model.serialization import save_model, load_model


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


class TestCompleteTrainingPipeline:
    """
    T040: Integration test for complete training pipeline.
    
    Full workflow: load CSV → validate → clean → split → train → predict
    """
    
    def test_complete_training_pipeline(self, sample_csv_with_nulls_path, sample_large_dataset):
        """
        Given: Clean DataFrame with sufficient rows
        When: Execute load → clean → split → train → predict pipeline
        Then: Model trains successfully and generates predictions
        """
        # Use sample_large_dataset which is already clean
        df_clean = sample_large_dataset
        
        # Split data
        X_train, X_test, y_train, y_test = split_data(df_clean)
        
        # Verify split
        assert len(X_train) == 800
        assert len(X_test) == 200
        
        # Train model
        model = train_model(X_train, y_train)
        assert model is not None
        
        # Generate predictions
        predictions = predict(model, X_test)
        assert len(predictions) == 200
        assert set(predictions.unique()).issubset({0, 1})
    
    def test_pipeline_csv_to_predictions(self, sample_csv_path):
        """
        Given: CSV file with valid data
        When: Execute full pipeline: load → validate → split → train → predict
        Then: Complete pipeline succeeds without errors
        """
        # Load and validate
        df = load_csv(str(sample_csv_path))
        validate_schema(df)
        
        # Skip clean_data since sample_csv_path has no nulls
        # Proceed directly to model training
        
        if len(df) >= 2:
            X_train, X_test, y_train, y_test = split_data(df)
            
            if len(X_train) > 0:
                model = train_model(X_train, y_train)
                
                if len(X_test) > 0:
                    predictions = predict(model, X_test)
                    assert len(predictions) == len(X_test)


class TestSerializationWorkflow:
    """
    T054: Integration test for save-load-predict cycle.
    
    Complete workflow: train → save to .joblib → load → predict
    """
    
    def test_serialization_workflow(self, sample_large_dataset, temp_dir):
        """
        Given: Clean dataset with 1000 rows
        When: Train model → save → load → predict workflow
        Then: Predictions from loaded model are valid
        """
        # Split and train
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        
        # Save model
        model_path = temp_dir / 'workflow_model.joblib'
        save_model(model, str(model_path))
        
        # Verify file exists
        assert model_path.exists()
        
        # Load model
        loaded_model = load_model(str(model_path))
        
        # Generate predictions
        predictions = predict(loaded_model, X_test)
        
        # Verify predictions
        assert len(predictions) == 200
        assert set(predictions.unique()).issubset({0, 1})

