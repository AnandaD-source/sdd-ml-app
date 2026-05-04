"""
Tests for model training and prediction module.

Contract-driven development: Tests define the expected behavior before implementation.
"""

import pytest
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from src.churn_model.model import split_data, train_model, predict
from src.churn_model.constants import (
    TEST_SIZE, TRAIN_SIZE, RANDOM_STATE, MODEL_RANDOM_STATE, MODEL_MAX_ITER,
    FEATURE_COLUMNS, TARGET_COLUMN
)


class TestSplitData:
    """Tests for split_data() function."""
    
    def test_split_data_exact_ratio(self, sample_large_dataset):
        """
        T035: Verify exact 80/20 train-test split ratio.
        
        Given: DataFrame with 1000 rows
        When: split_data() is called
        Then: X_train has 800 rows, X_test has 200 rows, y_train has 800 rows, y_test has 200 rows
        """
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        
        # Verify split sizes
        assert len(X_train) == 800, f"Expected 800 training samples, got {len(X_train)}"
        assert len(X_test) == 200, f"Expected 200 test samples, got {len(X_test)}"
        assert len(y_train) == 800, f"Expected 800 training labels, got {len(y_train)}"
        assert len(y_test) == 200, f"Expected 200 test labels, got {len(y_test)}"
        
        # Verify DataFrames/Series have data
        assert X_train.shape[1] == 3  # 3 features: Tenure, MonthlyCharges, TotalCharges
        assert X_test.shape[1] == 3
    
    def test_split_data_no_leakage(self, sample_large_dataset):
        """
        T036: Verify zero data leakage between train and test sets.
        
        Given: DataFrame with 1000 rows
        When: split_data() is called
        Then: No rows appear in both training and test sets
        """
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        
        # Verify no index overlap (data leakage check)
        train_indices = X_train.index.tolist()
        test_indices = X_test.index.tolist()
        
        overlap = set(train_indices) & set(test_indices)
        assert len(overlap) == 0, f"Data leakage detected: {len(overlap)} rows appear in both sets"
        
        # Verify all rows accounted for (sum of splits equals total)
        assert len(X_train) + len(X_test) == len(sample_large_dataset)
        assert len(y_train) + len(y_test) == len(sample_large_dataset)
    
    def test_split_data_reproducibility(self, sample_large_dataset):
        """
        T037: Verify reproducible split with random_state=42.
        
        Given: DataFrame with 1000 rows and random_state=42
        When: split_data() is called twice with same input
        Then: Both calls produce identical splits
        """
        X_train_1, X_test_1, y_train_1, y_test_1 = split_data(sample_large_dataset)
        X_train_2, X_test_2, y_train_2, y_test_2 = split_data(sample_large_dataset)
        
        # Verify indices match (deterministic split)
        assert X_train_1.index.equals(X_train_2.index), "Training indices differ between runs"
        assert X_test_1.index.equals(X_test_2.index), "Test indices differ between runs"
        assert y_train_1.index.equals(y_train_2.index), "Training labels indices differ"
        assert y_test_1.index.equals(y_test_2.index), "Test labels indices differ"
        
        # Verify values match
        pd.testing.assert_frame_equal(X_train_1, X_train_2)
        pd.testing.assert_frame_equal(X_test_1, X_test_2)
        pd.testing.assert_series_equal(y_train_1, y_train_2)
        pd.testing.assert_series_equal(y_test_1, y_test_2)
    
    def test_split_data_feature_extraction(self, sample_valid_data):
        """
        Test that split_data correctly extracts features and target.
        
        Given: DataFrame with Tenure, MonthlyCharges, TotalCharges, Churn columns
        When: split_data() is called
        Then: X contains only feature columns, y contains only Churn values
        """
        X_train, X_test, y_train, y_test = split_data(sample_valid_data)
        
        # Verify feature columns
        assert list(X_train.columns) == FEATURE_COLUMNS, f"Expected columns {FEATURE_COLUMNS}, got {list(X_train.columns)}"
        assert list(X_test.columns) == FEATURE_COLUMNS
        
        # Verify target is binary (0 or 1)
        assert set(y_train.unique()).issubset({0, 1}), f"y_train contains non-binary values: {y_train.unique()}"
        assert set(y_test.unique()).issubset({0, 1}), f"y_test contains non-binary values: {y_test.unique()}"


class TestTrainModel:
    """Tests for train_model() function."""
    
    def test_train_model_logistic_regression(self, sample_large_dataset):
        """
        T038: Verify model training produces LogisticRegression instance.
        
        Given: Training features and labels
        When: train_model() is called
        Then: Returns fitted LogisticRegression model
        """
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        
        model = train_model(X_train, y_train)
        
        # Verify correct model type
        assert isinstance(model, LogisticRegression), f"Expected LogisticRegression, got {type(model)}"
        
        # Verify model is fitted (has coef_ attribute)
        assert hasattr(model, 'coef_'), "Model not fitted; missing coef_ attribute"
        assert model.coef_ is not None
        assert model.coef_.shape == (1, 3), f"Unexpected coef_ shape: {model.coef_.shape}"
    
    def test_train_model_on_small_dataset(self, sample_valid_data):
        """
        Test that train_model works on small datasets.
        
        Given: Small training dataset (5 rows)
        When: train_model() is called
        Then: Returns trained model capable of predictions
        """
        X_train, X_test, y_train, y_test = split_data(sample_valid_data)
        
        model = train_model(X_train, y_train)
        
        # Verify model can make predictions
        assert model is not None
        assert hasattr(model, 'predict')
    
    def test_train_model_hyperparameters(self, sample_large_dataset):
        """
        Test that train_model uses correct hyperparameters.
        
        Given: Training data
        When: train_model() is called
        Then: Model uses random_state=42 and max_iter=1000
        """
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        
        model = train_model(X_train, y_train)
        
        # Verify hyperparameters
        assert model.random_state == MODEL_RANDOM_STATE, f"Expected random_state={MODEL_RANDOM_STATE}, got {model.random_state}"
        assert model.max_iter == MODEL_MAX_ITER, f"Expected max_iter={MODEL_MAX_ITER}, got {model.max_iter}"


class TestPredict:
    """Tests for predict() function."""
    
    def test_model_predictions_format(self, sample_large_dataset):
        """
        T039: Verify predictions are returned as binary values (0 or 1).
        
        Given: Trained model and test features
        When: predict() is called
        Then: Returns predictions as binary values (0 or 1)
        """
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        
        predictions = predict(model, X_test)
        
        # Verify predictions are Series
        assert isinstance(predictions, pd.Series), f"Expected Series, got {type(predictions)}"
        
        # Verify predictions are binary
        unique_predictions = set(predictions.unique())
        assert unique_predictions.issubset({0, 1}), f"Predictions contain non-binary values: {unique_predictions}"
        
        # Verify prediction count matches test set
        assert len(predictions) == len(X_test), f"Prediction count {len(predictions)} != test set size {len(X_test)}"
    
    def test_predict_probability_interpretation(self, sample_large_dataset):
        """
        Test that predictions are discrete (not probabilities).
        
        Given: Trained model and test features
        When: predict() is called
        Then: All predictions are exactly 0 or 1 (not probabilities like 0.7)
        """
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        
        predictions = predict(model, X_test)
        
        # Verify no floating-point values between 0 and 1
        assert all(p in [0, 1] for p in predictions), "Predictions contain non-discrete values"
    
    def test_predict_on_new_data(self, sample_large_dataset):
        """
        Test that trained model can predict on unseen test data.
        
        Given: Trained model and unseen test features
        When: predict() is called on test data
        Then: Returns predictions for all test rows
        """
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        
        predictions = predict(model, X_test)
        
        # Verify predictions generated for all test rows
        assert len(predictions) == len(X_test)
        assert not predictions.isnull().any(), "Predictions contain null values"


class TestTrainPredictIntegration:
    """Integration tests for training and prediction pipeline."""
    
    def test_complete_training_pipeline(self, sample_large_dataset):
        """
        T040: End-to-end integration test for training pipeline.
        
        Given: Clean DataFrame with 1000 rows
        When: split_data(), train_model(), and predict() are executed
        Then: Model trains successfully and produces predictions on test set
        """
        # Split data
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        
        # Verify split
        assert len(X_train) == 800
        assert len(X_test) == 200
        
        # Train model
        model = train_model(X_train, y_train)
        assert model is not None
        assert isinstance(model, LogisticRegression)
        
        # Generate predictions
        predictions = predict(model, X_test)
        assert len(predictions) == 200
        assert set(predictions.unique()).issubset({0, 1})
    
    def test_training_pipeline_small_dataset(self, sample_valid_data):
        """
        Integration test for training pipeline on small dataset.
        
        Given: Small clean DataFrame (5 rows)
        When: split_data(), train_model(), and predict() are executed
        Then: Pipeline completes without errors
        """
        X_train, X_test, y_train, y_test = split_data(sample_valid_data)
        
        # Model training may not be optimal on 5 rows, but should succeed
        if len(X_train) > 0 and len(y_train) > 0:
            model = train_model(X_train, y_train)
            if len(X_test) > 0:
                predictions = predict(model, X_test)
                assert len(predictions) == len(X_test)
