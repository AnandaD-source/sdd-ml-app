"""
Model serialization and deserialization module.

Handles saving and loading models in .joblib format.
"""

import logging
from pathlib import Path
from typing import Optional
from sklearn.linear_model import LogisticRegression
import joblib
from src.churn_model.errors import SerializationError

logger = logging.getLogger(__name__)


def save_model(model: LogisticRegression, output_path: str) -> None:
    """
    Serialize trained model to .joblib file.
    
    T055-T056: Implements model serialization using joblib.dump().
    T058: Validates file size after saving (> 0 bytes)
    T059: Handles OSError with clear error messages
    T060: Logs serialization success with file path and size
    
    Args:
        model: Trained LogisticRegression model
        output_path: Path where model should be saved
        
    Raises:
        SerializationError: If serialization fails
        OSError: If file cannot be written (e.g., permission denied)
    """
    try:
        output_path_obj = Path(output_path)
        
        # Ensure parent directory exists
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        # T056: Use joblib.dump() for .joblib format
        joblib.dump(model, str(output_path_obj))
        
        # T058: Validate file size (> 0 bytes)
        file_size = output_path_obj.stat().st_size
        if file_size == 0:
            raise SerializationError(f"Model file created but is empty (0 bytes)")
        
        # T060: Log serialization success
        logger.info(
            f"Model serialization successful: "
            f"path={str(output_path_obj)}, size={file_size} bytes, "
            f"model_type={type(model).__name__}"
        )
        
    except OSError as e:
        # T059: Handle OSError with clear message
        error_msg = f"Failed to save model to {output_path}: {str(e)}"
        logger.error(error_msg)
        raise SerializationError(error_msg) from e
    except Exception as e:
        error_msg = f"Unexpected error during model serialization: {str(e)}"
        logger.error(error_msg)
        raise SerializationError(error_msg) from e


def load_model(filepath: str) -> LogisticRegression:
    """
    Deserialize model from .joblib file.
    
    T057: Implements model deserialization using joblib.load()
    T061: Logs deserialization success with model type and file path
    
    Args:
        filepath: Path to .joblib model file
        
    Returns:
        Loaded LogisticRegression model
        
    Raises:
        SerializationError: If deserialization fails
        FileNotFoundError: If file does not exist
    """
    try:
        filepath_obj = Path(filepath)
        
        # Check if file exists
        if not filepath_obj.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        # Load model using joblib.load()
        model = joblib.load(str(filepath_obj))
        
        # Verify it's a LogisticRegression model
        if not isinstance(model, LogisticRegression):
            raise SerializationError(
                f"Loaded model is not LogisticRegression: {type(model).__name__}"
            )
        
        # T061: Log deserialization success
        logger.info(
            f"Model deserialization successful: "
            f"path={str(filepath_obj)}, "
            f"model_type={type(model).__name__}, "
            f"classes={list(model.classes_)}"
        )
        
        return model
        
    except FileNotFoundError:
        raise
    except Exception as e:
        error_msg = f"Failed to load model from {filepath}: {str(e)}"
        logger.error(error_msg)
        raise SerializationError(error_msg) from e

