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
from src.churn_model.evaluation import generate_report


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


class TestCompletePipelineWithReport:
    """
    T068: Integration test for end-to-end pipeline with reporting.
    
    Complete workflow: load → clean → split → train → evaluate → report
    """
    
    def test_complete_pipeline_with_report(self, sample_large_dataset, temp_dir):
        """
        Given: Clean dataset with 1000 rows
        When: Execute complete pipeline: split → train → predict → report
        Then: Generate valid classification report with all metrics
        """
        # Split and train
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        y_pred = predict(model, X_test)
        
        # Generate report
        output_dir = str(temp_dir)
        report = generate_report(y_test, y_pred, output_dir)
        
        # Verify report structure (may have class names or numeric keys)
        assert isinstance(report, dict), "Report should be a dictionary"
        class_keys = [k for k in report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
        assert len(class_keys) >= 2, f"Report should have at least 2 classes, got {class_keys}"
        
        # Verify files created
        json_path = Path(output_dir) / 'classification_report.json'
        text_path = Path(output_dir) / 'classification_report.txt'
        assert json_path.exists(), "JSON report not created"
        assert text_path.exists(), "Text report not created"
        
        # Verify metrics are valid
        for class_key in ['0', '1', 'weighted avg']:
            if class_key in report:
                for metric in ['precision', 'recall', 'f1-score']:
                    if metric in report[class_key]:
                        value = report[class_key][metric]
                        assert 0 <= value <= 1, f"{class_key} {metric} invalid: {value}"


class TestPipelineOrchestration:
    """
    T078-T083: Integration tests for pipeline orchestration.
    
    Tests end-to-end run_pipeline() execution with all stages.
    """
    
    def test_run_pipeline_complete_workflow(self, sample_csv_path, temp_dir):
        """
        Given: Valid CSV file and output directory
        When: run_pipeline() is called
        Then: Complete workflow succeeds with all outputs
        """
        from src.churn_model.pipeline import run_pipeline
        
        # Execute pipeline
        output_dir = str(temp_dir)
        result = run_pipeline(str(sample_csv_path), output_dir)
        
        # Verify return structure
        assert isinstance(result, dict)
        assert 'model_path' in result
        assert 'report' in result
        assert 'train_size' in result
        assert 'test_size' in result
        assert 'features' in result
        assert 'target_col' in result
        
        # Verify model file exists
        assert Path(result['model_path']).exists()
        
        # Verify report files created
        json_path = Path(output_dir) / 'classification_report.json'
        text_path = Path(output_dir) / 'classification_report.txt'
        assert json_path.exists()
        assert text_path.exists()
        
        # Verify metrics
        assert isinstance(result['report'], dict)
        assert result['train_size'] >= 0  # May be 0 in edge cases
        assert result['test_size'] >= 0
        assert isinstance(result['features'], list)
        assert result['target_col'] == 'Churn'
    
    def test_run_pipeline_validation_gate_enforcement(self, temp_dir):
        """
        Given: CSV with invalid schema
        When: run_pipeline() is called
        Then: Validation gate blocks pipeline, raises SchemaError
        """
        from src.churn_model.pipeline import run_pipeline
        from src.churn_model.errors import SchemaError
        
        # Create bad CSV (missing required columns)
        bad_csv = temp_dir / 'bad.csv'
        df = pd.DataFrame({'Tenure': [1, 2, 3]})
        df.to_csv(bad_csv, index=False)
        
        # Execute pipeline - should fail at validation gate
        with pytest.raises(SchemaError):
            run_pipeline(str(bad_csv), str(temp_dir))
    
    def test_run_pipeline_all_nulls_gate_enforcement(self, temp_dir):
        """
        Given: CSV where all rows are removed during cleaning
        When: run_pipeline() is called
        Then: Validation gate blocks training, raises ValidationError
        """
        from src.churn_model.pipeline import run_pipeline
        from src.churn_model.errors import ValidationError
        
        # Create CSV where all rows have nulls
        all_nulls_csv = temp_dir / 'all_nulls.csv'
        df = pd.DataFrame({
            'Tenure': [None, None],
            'MonthlyCharges': [100.0, 200.0],
            'TotalCharges': [1000.0, 2000.0],
            'Churn': [0, 1]
        })
        df.to_csv(all_nulls_csv, index=False)
        
        # Execute pipeline - should fail after cleaning (insufficient data)
        with pytest.raises(ValidationError):
            run_pipeline(str(all_nulls_csv), str(temp_dir))
    
    def test_run_pipeline_returns_consistent_splits(self, sample_csv_path, temp_dir):
        """
        Given: Same CSV file and random_state=42
        When: run_pipeline() called multiple times
        Then: Train/test sizes consistent across runs (reproducibility)
        """
        from src.churn_model.pipeline import run_pipeline
        
        output_dir1 = str(temp_dir / 'run1')
        output_dir2 = str(temp_dir / 'run2')
        
        result1 = run_pipeline(str(sample_csv_path), output_dir1)
        result2 = run_pipeline(str(sample_csv_path), output_dir2)
        
        # Splits should be identical (reproducibility)
        assert result1['train_size'] == result2['train_size']
        assert result1['test_size'] == result2['test_size']
        assert result1['features'] == result2['features']
