"""Custom domain exceptions for the financial intelligence system."""


class FinancialIntelligenceError(Exception):
    """Base exception for all system errors."""


class UnsafeSQLError(FinancialIntelligenceError):
    """Raised when a SQL query fails read-only or safety validation."""


class QueryExecutionError(FinancialIntelligenceError):
    """Raised when SQLite query execution fails or times out."""


class DocumentIngestionError(FinancialIntelligenceError):
    """Raised when document loading or preprocessing fails."""


class ModelArtifactError(FinancialIntelligenceError):
    """Raised when ML model artifacts are missing or invalid."""


class PromptInjectionError(FinancialIntelligenceError):
    """Raised when unsafe prompt injection patterns are detected."""
