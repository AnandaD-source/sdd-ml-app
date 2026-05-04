"""
Model evaluation and reporting module.

Generates classification metrics in JSON and text formats.
"""

import logging
import json
from pathlib import Path
from typing import Dict, Any
import pandas as pd
from sklearn.metrics import classification_report
from src.churn_model.errors import SerializationError

logger = logging.getLogger(__name__)


def generate_report(y_test: pd.Series, y_pred: pd.Series, output_dir: str) -> Dict[str, Any]:
    """
    Generate classification report with metrics in JSON and text formats.
    
    T069-T076: Implements comprehensive evaluation metrics and reporting.
    - Computes precision, recall, F1-score for both classes
    - Validates metric ranges
    - Exports to JSON and human-readable text formats
    - Logs all operations
    
    Args:
        y_test: True test labels (binary: 0 or 1)
        y_pred: Predicted labels (binary: 0 or 1)
        output_dir: Directory to save report files
        
    Returns:
        Dictionary of metrics with structure:
        {
            '0': {'precision': float, 'recall': float, 'f1-score': float, 'support': int},
            '1': {'precision': float, 'recall': float, 'f1-score': float, 'support': int},
            'weighted avg': {'precision': float, 'recall': float, 'f1-score': float, 'support': int}
        }
        
    Raises:
        SerializationError: If report generation or file writing fails
    """
    try:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # T070-T071: Compute classification report using sklearn
        report_dict = classification_report(
            y_test, 
            y_pred,
            output_dict=True,
            target_names=['No Churn', 'Churn'],
            zero_division=0
        )
        
        # T074: Validate metric ranges
        for class_key in list(report_dict.keys()):
            if isinstance(report_dict[class_key], dict):
                for metric in ['precision', 'recall', 'f1-score']:
                    if metric in report_dict[class_key]:
                        value = report_dict[class_key][metric]
                        if not (0 <= value <= 1):
                            raise ValueError(
                                f"Invalid metric value for {class_key} {metric}: {value}"
                            )
        
        # T072: Export to JSON
        json_path = output_path / 'classification_report.json'
        try:
            with open(json_path, 'w') as f:
                json.dump(report_dict, f, indent=2)
        except Exception as e:
            error_msg = f"Failed to save JSON report: {str(e)}"
            logger.error(error_msg)
            raise SerializationError(error_msg) from e
        
        # T073: Export to human-readable text format
        text_path = output_path / 'classification_report.txt'
        try:
            text_report = classification_report(
                y_test,
                y_pred,
                target_names=['No Churn', 'Churn'],
                zero_division=0
            )
            with open(text_path, 'w') as f:
                f.write(text_report)
        except Exception as e:
            error_msg = f"Failed to save text report: {str(e)}"
            logger.error(error_msg)
            raise SerializationError(error_msg) from e
        
        # T075: Log report generation success
        logger.info(
            f"Classification report generated: "
            f"json_path={str(json_path)}, text_path={str(text_path)}, "
            f"test_samples={len(y_test)}, "
            f"weighted_precision={report_dict.get('weighted avg', {}).get('precision', 0):.3f}, "
            f"weighted_recall={report_dict.get('weighted avg', {}).get('recall', 0):.3f}, "
            f"weighted_f1={report_dict.get('weighted avg', {}).get('f1-score', 0):.3f}"
        )
        
        return report_dict
        
    except SerializationError:
        raise
    except Exception as e:
        error_msg = f"Unexpected error generating report: {str(e)}"
        logger.error(error_msg)
        raise SerializationError(error_msg) from e

