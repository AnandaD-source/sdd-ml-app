"""
Tests for model serialization and deserialization module.

Contract-driven development: Tests define the expected behavior before implementation.
"""

import pytest
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from src.churn_model.model import split_data, train_model, predict
from src.churn_model.serialization import save_model, load_model


class TestSaveModel:
    """Tests for save_model() function."""
    
    def test_save_model_creates_file(self, sample_large_dataset, temp_dir):
        """
        T049: Verify save_model() creates a .joblib file.
        
        Given: Trained LogisticRegression model
        When: save_model() is called with output path
        Then: .joblib file is created at specified path
        """
        # Train a model
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        
        # Save model
        output_path = temp_dir / 'test_model.joblib'
        save_model(model, str(output_path))
        
        # Verify file exists
        assert output_path.exists(), f"Model file not created at {output_path}"
        assert output_path.suffix == '.joblib', "File is not .joblib format"
    
    def test_save_model_file_size(self, sample_large_dataset, temp_dir):
        """
        T050: Verify saved model file has non-zero size.
        
        Given: Trained LogisticRegression model
        When: save_model() is called
        Then: Created file is > 0 bytes
        """
        # Train a model
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        
        # Save model
        output_path = temp_dir / 'test_model.joblib'
        save_model(model, str(output_path))
        
        # Verify file size
        file_size = output_path.stat().st_size
        assert file_size > 0, f"Model file is empty (0 bytes)"
    
    def test_save_model_permission_error(self, sample_large_dataset, tmp_path):
        """
        T053: Verify save_model() handles permission errors gracefully.
        
        Given: Trained model and restricted directory
        When: save_model() attempts to write to restricted location
        Then: Raises OSError or SerializationError with descriptive message
        """
        # Train a model
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        
        from src.churn_model.errors import SerializationError
        
        # Use a path with null bytes or other invalid characters that will fail
        invalid_path = str(tmp_path / "model\x00invalid.joblib")
        
        with pytest.raises((OSError, SerializationError)):
            save_model(model, invalid_path)


class TestLoadModel:
    """Tests for load_model() function."""
    
    def test_load_model_returns_logistic_regression(self, sample_large_dataset, temp_dir):
        """
        T051: Verify load_model() returns LogisticRegression instance.
        
        Given: Saved .joblib model file
        When: load_model() is called with file path
        Then: Returns LogisticRegression object with coef_ attribute
        """
        # Train and save model
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        
        model_path = temp_dir / 'test_model.joblib'
        save_model(model, str(model_path))
        
        # Load model
        loaded_model = load_model(str(model_path))
        
        # Verify type and attributes
        assert isinstance(loaded_model, LogisticRegression)
        assert hasattr(loaded_model, 'coef_')
        assert loaded_model.coef_ is not None
    
    def test_load_model_predictions_match_original(self, sample_large_dataset, temp_dir):
        """
        T052: Verify predictions from loaded model match original model.
        
        Given: Original trained model and saved .joblib file
        When: load_model() loads the saved model and makes predictions
        Then: Predictions are identical to original model predictions
        """
        # Train and save model
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        
        # Get predictions from original model
        original_predictions = predict(model, X_test)
        
        # Save and load model
        model_path = temp_dir / 'test_model.joblib'
        save_model(model, str(model_path))
        loaded_model = load_model(str(model_path))
        
        # Get predictions from loaded model
        loaded_predictions = predict(loaded_model, X_test)
        
        # Verify predictions match
        pd.testing.assert_series_equal(original_predictions, loaded_predictions)
    
    def test_load_model_file_not_found(self, temp_dir):
        """
        Test error handling when loading non-existent file.
        
        Given: Non-existent file path
        When: load_model() is called
        Then: Raises FileNotFoundError or appropriate error
        """
        from src.churn_model.errors import SerializationError
        
        missing_path = temp_dir / 'nonexistent_model.joblib'
        
        with pytest.raises((FileNotFoundError, SerializationError)):
            load_model(str(missing_path))


class TestSerializationRoundtrip:
    """Integration tests for serialization round-trip."""
    
    def test_save_load_predict_cycle(self, sample_large_dataset, temp_dir):
        """
        T054: Integration test for save-load-predict cycle.
        
        Given: Trained model, test data
        When: Save model → load model → generate predictions
        Then: Complete cycle succeeds and predictions are valid
        """
        # Train model
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        
        # Save model
        model_path = temp_dir / 'cycle_test_model.joblib'
        save_model(model, str(model_path))
        
        # Load model
        loaded_model = load_model(str(model_path))
        
        # Generate predictions
        predictions = predict(loaded_model, X_test)
        
        # Verify predictions
        assert len(predictions) == len(X_test)
        assert set(predictions.unique()).issubset({0, 1})
        assert not predictions.isnull().any()
    
    def test_serialization_preserves_model_state(self, sample_large_dataset, temp_dir):
        """
        Test that serialization preserves all model state and hyperparameters.
        
        Given: Trained model
        When: Model is saved and loaded
        Then: All attributes (coef_, intercept_, classes_, etc.) match original
        """
        # Train model
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        original_model = train_model(X_train, y_train)
        
        # Save and load
        model_path = temp_dir / 'state_test_model.joblib'
        save_model(original_model, str(model_path))
        loaded_model = load_model(str(model_path))
        
        # Compare coefficients
        assert original_model.coef_.shape == loaded_model.coef_.shape
        assert (original_model.coef_ == loaded_model.coef_).all()
        
        # Compare intercept
        assert original_model.intercept_ == loaded_model.intercept_
        
        # Compare classes
        assert list(original_model.classes_) == list(loaded_model.classes_)
