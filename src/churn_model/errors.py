"""
Custom exceptions for the churn prediction pipeline.

Defines domain-specific exceptions for validation and data quality issues.
"""


class ChurnModelError(Exception):
    """Base exception for churn model errors."""
    pass


class SchemaError(ChurnModelError):
    """Raised when data schema validation fails."""
    pass


class ValidationError(ChurnModelError):
    """Raised when data validation fails."""
    pass


class DataError(ChurnModelError):
    """Raised when data quality issues are detected."""
    pass


class SerializationError(ChurnModelError):
    """Raised when model serialization/deserialization fails."""
    pass
