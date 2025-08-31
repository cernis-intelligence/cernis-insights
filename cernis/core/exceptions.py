"""Custom exceptions for cernis-insights."""


class CernisError(Exception):
    """Base exception for all cernis errors."""

    pass


class IngestionError(CernisError):
    """Failed to load or parse input data."""

    pass


class SummarizationError(CernisError):
    """LLM summarization failed."""

    pass


class EmbeddingError(CernisError):
    """Embedding generation failed."""

    pass


class ClusteringError(CernisError):
    """Clustering algorithm failed."""

    pass


class CheckpointError(CernisError):
    """Checkpoint save/load failed."""

    pass


class PrivacyError(CernisError):
    """Privacy validation or PII stripping failed."""

    pass


class ConfigurationError(CernisError):
    """Invalid configuration."""

    pass
