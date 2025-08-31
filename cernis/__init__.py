"""
cernis-insights: Privacy-preserving pattern extraction from unstructured data at scale.

Inspired by Anthropic's CLIO methodology.
"""

from cernis.core.types import Cluster, PipelineResult, Record, Summary
from cernis.core.config import PipelineConfig, PrivacyConfig
from cernis.core.pipeline import Pipeline

from cernis.summarize.openai import OpenAISummarizer
from cernis.summarize.anthropic import AnthropicSummarizer

from cernis.embed.openai import OpenAIEmbedder

from cernis.cluster.kmeans import KMeansClusterer
from cernis.cluster.hdbscan_clusterer import HDBSCANClusterer

__version__ = "0.1.0"

__all__ = [
    # Core types
    "Record",
    "Summary",
    "Cluster",
    "PipelineResult",
    # Config
    "PipelineConfig",
    "PrivacyConfig",
    # Pipeline
    "Pipeline",
    # Summarizers
    "OpenAISummarizer",
    "AnthropicSummarizer",
    # Embedders
    "OpenAIEmbedder",
    # Clusterers
    "KMeansClusterer",
    "HDBSCANClusterer",
]
