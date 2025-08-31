"""Data ingestion module."""

from cernis.ingest.base import BaseLoader
from cernis.ingest.json_loader import JSONLoader, CSVLoader

# HuggingFace loader (optional dependency)
try:
    from cernis.ingest.hf_loader import HuggingFaceLoader, load_hf_dataset
except ImportError:
    HuggingFaceLoader = None
    load_hf_dataset = None

__all__ = [
    "BaseLoader",
    "JSONLoader",
    "CSVLoader",
    "HuggingFaceLoader",
    "load_hf_dataset",
]
