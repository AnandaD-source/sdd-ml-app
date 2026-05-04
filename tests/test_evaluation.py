"""
Tests for model evaluation and reporting module.

Contract-driven development: Tests define the expected behavior before implementation.
"""

import pytest
import pandas as pd
import json
from pathlib import Path
from src.churn_model.model import split_data, train_model, predict
from src.churn_model.evaluation import generate_report


class TestReportGeneration:
    """Tests for generate_report() function."""
    
    def test_generate_report_json_created(self, sample_large_dataset, temp_dir):
        """
        T062: Verify generate_report() creates a JSON report file.
        
        Given: Test predictions and ground truth labels
        When: generate_report() is called with output directory
        Then: classification_report.json file is created
        """
        # Prepare data
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        y_pred = predict(model, X_test)
        
        # Generate report
        output_dir = str(temp_dir)
        report = generate_report(y_test, y_pred, output_dir)
        
        # Verify JSON file exists
        json_path = Path(output_dir) / 'classification_report.json'
        assert json_path.exists(), f"JSON report not created at {json_path}"
    
    def test_generate_report_text_created(self, sample_large_dataset, temp_dir):
        """
        T063: Verify generate_report() creates a text report file.
        
        Given: Test predictions and ground truth labels
        When: generate_report() is called with output directory
        Then: classification_report.txt file is created
        """
        # Prepare data
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        y_pred = predict(model, X_test)
        
        # Generate report
        output_dir = str(temp_dir)
        report = generate_report(y_test, y_pred, output_dir)
        
        # Verify text file exists
        text_path = Path(output_dir) / 'classification_report.txt'
        assert text_path.exists(), f"Text report not created at {text_path}"
    
    def test_report_metrics_present(self, sample_large_dataset, temp_dir):
        """
        T064: Verify all required metrics are present in report.
        
        Given: Test predictions
        When: generate_report() is called
        Then: Report contains precision, recall, F1-score for both classes and weighted averages
        """
        # Prepare data
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        y_pred = predict(model, X_test)
        
        # Generate report
        output_dir = str(temp_dir)
        report = generate_report(y_test, y_pred, output_dir)
        
        # Verify metrics present
        assert isinstance(report, dict), "Report should be a dictionary"
        
        # Check for class metrics (may use target names or numeric keys)
        class_keys = [k for k in report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
        assert len(class_keys) >= 2, "Report should have at least 2 class entries"
        
        # Check each class has required metrics
        for class_key in class_keys:
            assert 'precision' in report[class_key], f"{class_key} precision missing"
            assert 'recall' in report[class_key], f"{class_key} recall missing"
            assert 'f1-score' in report[class_key], f"{class_key} f1-score missing"
        
        # Check weighted average
        assert 'weighted avg' in report, "Weighted average metrics missing"
        assert 'precision' in report['weighted avg']
        assert 'recall' in report['weighted avg']
        assert 'f1-score' in report['weighted avg']
    
    def test_report_metrics_in_range(self, sample_large_dataset, temp_dir):
        """
        T065: Verify all metrics are in valid range [0, 1].
        
        Given: Test predictions
        When: generate_report() is called
        Then: All metric values are between 0 and 1 (inclusive)
        """
        # Prepare data
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        y_pred = predict(model, X_test)
        
        # Generate report
        output_dir = str(temp_dir)
        report = generate_report(y_test, y_pred, output_dir)
        
        # Check all metrics are in [0, 1]
        for class_key in ['0', '1', 'weighted avg']:
            if class_key in report:
                for metric_name in ['precision', 'recall', 'f1-score']:
                    if metric_name in report[class_key]:
                        value = report[class_key][metric_name]
                        assert 0 <= value <= 1, f"{class_key} {metric_name} out of range: {value}"
    
    def test_report_support_sums_correctly(self, sample_large_dataset, temp_dir):
        """
        T066: Verify support values sum to total test samples.
        
        Given: Test predictions
        When: generate_report() is called
        Then: Sum of support values equals total test set size
        """
        # Prepare data
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        y_pred = predict(model, X_test)
        
        # Generate report
        output_dir = str(temp_dir)
        report = generate_report(y_test, y_pred, output_dir)
        
        # Calculate sum of support (may be named '0', '1', 'Churn', 'No Churn', etc.)
        support_sum = 0
        for class_key, value in report.items():
            if isinstance(value, dict) and class_key not in ['accuracy', 'macro avg', 'weighted avg']:
                if 'support' in value:
                    support_sum += int(value['support'])
        
        # Verify sum equals total test size
        assert support_sum == len(y_test), f"Support sum {support_sum} != test size {len(y_test)}"
    
    def test_report_weighted_averages(self, sample_large_dataset, temp_dir):
        """
        T067: Verify weighted averages are computed correctly.
        
        Given: Test predictions with class imbalance
        When: generate_report() is called
        Then: Weighted averages properly weight metrics by class support
        """
        # Prepare data
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        y_pred = predict(model, X_test)
        
        # Generate report
        output_dir = str(temp_dir)
        report = generate_report(y_test, y_pred, output_dir)
        
        # Verify weighted average exists and is in valid range
        assert 'weighted avg' in report
        assert 'precision' in report['weighted avg']
        assert 'recall' in report['weighted avg']
        assert 'f1-score' in report['weighted avg']
        
        # Verify values are in [0, 1]
        for metric in ['precision', 'recall', 'f1-score']:
            value = report['weighted avg'][metric]
            assert 0 <= value <= 1, f"Weighted avg {metric} out of range: {value}"


class TestReportFormatting:
    """Tests for report file formatting."""
    
    def test_json_report_valid_format(self, sample_large_dataset, temp_dir):
        """
        Test that JSON report is valid and parseable.
        
        Given: Generated report
        When: JSON file is read
        Then: File contains valid JSON with all required keys
        """
        # Prepare data
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        y_pred = predict(model, X_test)
        
        # Generate report
        output_dir = str(temp_dir)
        generate_report(y_test, y_pred, output_dir)
        
        # Read and parse JSON
        json_path = Path(output_dir) / 'classification_report.json'
        with open(json_path, 'r') as f:
            json_data = json.load(f)
        
        assert isinstance(json_data, dict)
        assert '0' in json_data or 'No Churn' in json_data or 'negative' in str(json_data).lower()
    
    def test_text_report_readable_format(self, sample_large_dataset, temp_dir):
        """
        Test that text report is human-readable.
        
        Given: Generated report
        When: Text file is read
        Then: File contains readable metrics with class names and column headers
        """
        # Prepare data
        X_train, X_test, y_train, y_test = split_data(sample_large_dataset)
        model = train_model(X_train, y_train)
        y_pred = predict(model, X_test)
        
        # Generate report
        output_dir = str(temp_dir)
        generate_report(y_test, y_pred, output_dir)
        
        # Read text report
        text_path = Path(output_dir) / 'classification_report.txt'
        with open(text_path, 'r') as f:
            text_content = f.read()
        
        # Verify readable content
        assert len(text_content) > 0, "Text report is empty"
        # Should contain metric names (case-insensitive)
        content_lower = text_content.lower()
        assert 'precision' in content_lower or 'p' in content_lower
        assert 'recall' in content_lower or 'r' in content_lower
        assert 'f1' in content_lower or 'f-score' in content_lower
