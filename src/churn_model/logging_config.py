"""
Logging configuration for the churn prediction pipeline.

Sets up standardized logging with appropriate levels and formatting.
"""

import logging
import sys
from pathlib import Path


def setup_logging(name: str = "churn_model", level: int = logging.INFO) -> logging.Logger:
    """
    Configure and return a logger for the application.
    
    Args:
        name: Logger name
        level: Logging level (default: INFO)
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(formatter)
    
    # Add handler if not already present
    if not logger.handlers:
        logger.addHandler(console_handler)
    
    return logger


# Module-level logger
logger = setup_logging()
