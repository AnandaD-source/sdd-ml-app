"""
Main pipeline orchestration module.

Coordinates the entire churn prediction workflow:
load → validate → clean → split → train → serialize → evaluate
"""

import logging
from typing import Dict, Any
from pathlib import Path

logger = logging.getLogger(__name__)


def run_pipeline(csv_path: str, output_dir: str) -> Dict[str, Any]:
    """
    Execute the complete churn prediction pipeline.
    
    Args:
        csv_path: Path to input CSV file
        output_dir: Directory for output artifacts
        
    Returns:
        Dictionary with model_path, report, train_size, test_size
    """
    pass
