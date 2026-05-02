"""
Churn Prediction Model Package

A machine learning pipeline for predicting customer churn using Scikit-learn.
Enforces data validation, trains on an 80/20 split, and produces classification metrics.
"""

__version__ = "0.1.0"

from .data import load_csv, validate_schema, clean_data, get_cleaned_dataset
from .model import split_data, train_model, predict
from .serialization import save_model, load_model
from .evaluation import generate_report
from .pipeline import run_pipeline

__all__ = [
    "load_csv",
    "validate_schema",
    "clean_data",
    "get_cleaned_dataset",
    "split_data",
    "train_model",
    "predict",
    "save_model",
    "load_model",
    "generate_report",
    "run_pipeline",
]
