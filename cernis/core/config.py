"""Configuration management for cernis-insights."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class PrivacyConfig:
    """Privacy-related settings."""

    strip_pii: bool = True
    pii_types: list[str] = field(
        default_factory=lambda: ["email", "phone", "ssn", "credit_card", "ip_address"]
    )
    min_cluster_size: int = 10
    merge_small_clusters: bool = True
    anonymize_summaries: bool = True
    anonymization_instruction: str = "Omit any specific names, IDs, or identifying details."


@dataclass
class SummarizerConfig:
    """Summarizer settings."""

    provider: Literal["openai", "anthropic", "ollama"] = "openai"
    model: str = "gpt-4o-mini"
    prompt: str | None = None
    max_tokens: int = 1024


@dataclass
class EmbedderConfig:
    """Embedder settings."""

    provider: Literal["openai", "local"] = "openai"
    model: str = "text-embedding-3-small"
    batch_size: int = 100


@dataclass
class ClustererConfig:
    """Clustering settings."""

    algorithm: Literal["kmeans", "hdbscan"] = "kmeans"
    n_clusters: int = 50  # For kmeans
    min_cluster_size: int = 10  # For HDBSCAN
    min_samples: int = 5  # For HDBSCAN


@dataclass
class CacheConfig:
    """Caching settings."""

    enabled: bool = True
    directory: str = "./.cernis_cache"
    ttl_seconds: int = 86400  # 24 hours


@dataclass
class CheckpointConfig:
    """Checkpoint settings."""

    enabled: bool = True
    directory: str = "./.cernis_checkpoints"
    save_interval: int = 500  # Save every N records


@dataclass
class PipelineConfig:
    """Main pipeline configuration."""

    # Processing settings
    batch_size: int = 50
    max_concurrent: int = 10
    retry_attempts: int = 3
    retry_delay: float = 1.0

    # Component configs
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    summarizer: SummarizerConfig = field(default_factory=SummarizerConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    clusterer: ClustererConfig = field(default_factory=ClustererConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    # Hierarchy settings
    hierarchy_max_depth: int = 3
    hierarchy_target_clusters_per_level: int = 10

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        """Load configuration from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)

        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipelineConfig:
        """Create config from dictionary."""
        config = cls()

        # Top-level settings
        if "batch_size" in data:
            config.batch_size = data["batch_size"]
        if "max_concurrent" in data:
            config.max_concurrent = data["max_concurrent"]
        if "retry_attempts" in data:
            config.retry_attempts = data["retry_attempts"]
        if "retry_delay" in data:
            config.retry_delay = data["retry_delay"]

        # Privacy config
        if "privacy" in data:
            p = data["privacy"]
            config.privacy = PrivacyConfig(
                strip_pii=p.get("strip_pii", True),
                pii_types=p.get("pii_types", config.privacy.pii_types),
                min_cluster_size=p.get("min_cluster_size", 10),
                merge_small_clusters=p.get("merge_small_clusters", True),
                anonymize_summaries=p.get("anonymize_summaries", True),
            )

        # Summarizer config
        if "summarizer" in data:
            s = data["summarizer"]
            config.summarizer = SummarizerConfig(
                provider=s.get("provider", "openai"),
                model=s.get("model", "gpt-4o-mini"),
                prompt=s.get("prompt"),
                max_tokens=s.get("max_tokens", 1024),
            )

        # Embedder config
        if "embedder" in data:
            e = data["embedder"]
            config.embedder = EmbedderConfig(
                provider=e.get("provider", "openai"),
                model=e.get("model", "text-embedding-3-small"),
                batch_size=e.get("batch_size", 100),
            )

        # Clusterer config
        if "clusterer" in data:
            c = data["clusterer"]
            config.clusterer = ClustererConfig(
                algorithm=c.get("algorithm", "kmeans"),
                n_clusters=c.get("n_clusters", 50),
                min_cluster_size=c.get("min_cluster_size", 10),
                min_samples=c.get("min_samples", 5),
            )

        # Cache config
        if "cache" in data:
            c = data["cache"]
            config.cache = CacheConfig(
                enabled=c.get("enabled", True),
                directory=c.get("directory", "./.cernis_cache"),
                ttl_seconds=c.get("ttl_seconds", 86400),
            )

        # Checkpoint config
        if "checkpoint" in data:
            c = data["checkpoint"]
            config.checkpoint = CheckpointConfig(
                enabled=c.get("enabled", True),
                directory=c.get("directory", "./.cernis_checkpoints"),
                save_interval=c.get("save_interval", 500),
            )

        # Hierarchy settings
        if "hierarchy" in data:
            h = data["hierarchy"]
            config.hierarchy_max_depth = h.get("max_depth", 3)
            config.hierarchy_target_clusters_per_level = h.get("target_clusters_per_level", 10)

        return config

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to YAML file."""
        data = {
            "batch_size": self.batch_size,
            "max_concurrent": self.max_concurrent,
            "retry_attempts": self.retry_attempts,
            "privacy": {
                "strip_pii": self.privacy.strip_pii,
                "min_cluster_size": self.privacy.min_cluster_size,
                "merge_small_clusters": self.privacy.merge_small_clusters,
                "anonymize_summaries": self.privacy.anonymize_summaries,
            },
            "summarizer": {
                "provider": self.summarizer.provider,
                "model": self.summarizer.model,
                "prompt": self.summarizer.prompt,
            },
            "embedder": {
                "provider": self.embedder.provider,
                "model": self.embedder.model,
            },
            "clusterer": {
                "algorithm": self.clusterer.algorithm,
                "n_clusters": self.clusterer.n_clusters,
                "min_cluster_size": self.clusterer.min_cluster_size,
            },
            "cache": {
                "enabled": self.cache.enabled,
                "directory": self.cache.directory,
            },
            "checkpoint": {
                "enabled": self.checkpoint.enabled,
                "directory": self.checkpoint.directory,
            },
        }

        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
