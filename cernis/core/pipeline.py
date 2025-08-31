"""Main pipeline orchestrator."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from tqdm import tqdm

from cernis.core.config import PipelineConfig
from cernis.core.types import Cluster, PipelineResult, Record, Summary

from cernis.ingest.json_loader import JSONLoader, CSVLoader
from cernis.summarize.base import BaseSummarizer
from cernis.summarize.openai import OpenAISummarizer
from cernis.embed.base import BaseEmbedder
from cernis.embed.openai import OpenAIEmbedder
from cernis.cluster.base import BaseClusterer
from cernis.cluster.kmeans import KMeansClusterer
from cernis.cluster.hdbscan_clusterer import HDBSCANClusterer
from cernis.cluster.labeler import ClusterLabeler, SimpleLabeler
from cernis.reduce.hierarchy import HierarchyReducer
from cernis.privacy.pii import PIIStripper
from cernis.privacy.threshold import ThresholdEnforcer
from cernis.storage.cache import DiskCache
from cernis.storage.checkpoint import CheckpointManager


class Pipeline:
    """
    Main pipeline for processing unstructured text data.

    Implements the CLIO methodology:
    Ingest → Summarize → Embed → Cluster → Reduce → Visualize
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        summarizer: BaseSummarizer | None = None,
        embedder: BaseEmbedder | None = None,
        clusterer: BaseClusterer | None = None,
        verbose: bool = True,
    ):
        """
        Initialize pipeline.

        Args:
            config: Pipeline configuration. Uses defaults if None.
            summarizer: Custom summarizer. Created from config if None.
            embedder: Custom embedder. Created from config if None.
            clusterer: Custom clusterer. Created from config if None.
            verbose: Whether to show progress output.
        """
        self.config = config or PipelineConfig()
        self.verbose = verbose
        self.console = Console()

        # Initialize components
        self.summarizer = summarizer or self._create_summarizer()
        self.embedder = embedder or self._create_embedder()
        self.clusterer = clusterer or self._create_clusterer()

        # Initialize privacy components
        self.pii_stripper = PIIStripper(
            pii_types=self.config.privacy.pii_types
        ) if self.config.privacy.strip_pii else None

        self.threshold_enforcer = ThresholdEnforcer(
            min_size=self.config.privacy.min_cluster_size,
            merge_small=self.config.privacy.merge_small_clusters,
        )

        # Initialize storage
        self.cache = DiskCache(
            cache_dir=self.config.cache.directory,
            default_ttl=self.config.cache.ttl_seconds,
        ) if self.config.cache.enabled else None

        self.checkpoint = CheckpointManager(
            checkpoint_dir=self.config.checkpoint.directory,
        ) if self.config.checkpoint.enabled else None

        # Initialize hierarchy reducer
        self.reducer = HierarchyReducer(
            max_depth=self.config.hierarchy_max_depth,
            target_clusters_per_level=self.config.hierarchy_target_clusters_per_level,
            min_cluster_size=self.config.privacy.min_cluster_size,
        )

    def _create_summarizer(self) -> BaseSummarizer:
        """Create summarizer from config."""
        cfg = self.config.summarizer

        if cfg.provider == "openai":
            return OpenAISummarizer(
                model=cfg.model,
                prompt=cfg.prompt,
                max_tokens=cfg.max_tokens,
            )
        elif cfg.provider == "anthropic":
            from cernis.summarize.anthropic import AnthropicSummarizer

            return AnthropicSummarizer(
                model=cfg.model,
                prompt=cfg.prompt,
                max_tokens=cfg.max_tokens,
            )
        else:
            raise ValueError(f"Unknown summarizer provider: {cfg.provider}")

    def _create_embedder(self) -> BaseEmbedder:
        """Create embedder from config."""
        cfg = self.config.embedder

        if cfg.provider == "openai":
            return OpenAIEmbedder(
                model=cfg.model,
                batch_size=cfg.batch_size,
            )
        elif cfg.provider == "local":
            from cernis.embed.openai import LocalEmbedder

            return LocalEmbedder(model=cfg.model)
        else:
            raise ValueError(f"Unknown embedder provider: {cfg.provider}")

    def _create_clusterer(self) -> BaseClusterer:
        """Create clusterer from config."""
        cfg = self.config.clusterer

        if cfg.algorithm == "kmeans":
            return KMeansClusterer(n_clusters=cfg.n_clusters)
        elif cfg.algorithm == "hdbscan":
            return HDBSCANClusterer(
                min_cluster_size=cfg.min_cluster_size,
                min_samples=cfg.min_samples,
            )
        else:
            raise ValueError(f"Unknown clustering algorithm: {cfg.algorithm}")

    def _log(self, message: str, style: str = ""):
        """Log message if verbose mode is on."""
        if self.verbose:
            if style:
                self.console.print(f"[{style}]{message}[/{style}]")
            else:
                self.console.print(message)

    def load(self, source: str | Path) -> list[Record]:
        """
        Load records from a file.

        Args:
            source: Path to JSON, JSONL, or CSV file.

        Returns:
            List of Record objects.
        """
        source = Path(source)
        suffix = source.suffix.lower()

        if suffix in (".json", ".jsonl", ".ndjson"):
            loader = JSONLoader()
        elif suffix == ".csv":
            loader = CSVLoader()
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        records = loader.load(str(source))

        # Strip PII if enabled
        if self.pii_stripper:
            for record in records:
                record.content = self.pii_stripper.strip(record.content)

        return records

    async def run(
        self,
        source: str | Path | list[Record],
        resume: bool = False,
    ) -> PipelineResult:
        """
        Run the full pipeline.

        Args:
            source: File path or list of Record objects.
            resume: Whether to resume from checkpoint if available.

        Returns:
            PipelineResult with clusters and hierarchy.
        """
        start_time = time.time()

        # Stage 1: Ingest
        self._log("Stage 1: Ingesting data...", "bold blue")

        # Check for checkpoint resumption
        if resume and self.checkpoint:
            cached_records = self.checkpoint.load_records()
            if cached_records:
                records = cached_records
                self._log(f"  Resumed {len(records):,} records from checkpoint")
            elif isinstance(source, list):
                records = source
            else:
                records = self.load(source)
        elif isinstance(source, list):
            records = source
        else:
            records = self.load(source)

        self._log(f"  Loaded {len(records):,} records")

        if self.checkpoint:
            self.checkpoint.save_sync("records", records)

        # Stage 2: Summarize
        self._log("Stage 2: Summarizing records...", "bold blue")

        summaries = await self._summarize_with_cache(records)
        self._log(f"  Generated {len(summaries):,} summaries")

        if self.checkpoint:
            self.checkpoint.save_sync("summaries", summaries)

        # Stage 3: Embed
        self._log("Stage 3: Generating embeddings...", "bold blue")

        summaries = await self._embed_with_cache(summaries)
        embedded_count = sum(1 for s in summaries if s.embedding is not None)
        self._log(f"  Generated {embedded_count:,} embeddings")

        if self.checkpoint:
            self.checkpoint.save_sync("embeddings", summaries)

        # Stage 4: Cluster
        self._log("Stage 4: Clustering...", "bold blue")

        clusters = self.clusterer.cluster_summaries(summaries)
        self._log(f"  Created {len(clusters)} clusters")

        if self.checkpoint:
            self.checkpoint.save_sync("clusters", clusters)

        # Stage 5: Apply privacy threshold
        self._log("Stage 5: Applying privacy thresholds...", "bold blue")

        stats_before = self.threshold_enforcer.get_stats(clusters)
        clusters = self.threshold_enforcer.filter(clusters)
        stats_after = self.threshold_enforcer.get_stats(clusters)
        self._log(f"  Filtered from {stats_before['total']} to {stats_after['total']} clusters")

        # Stage 6: Build hierarchy
        self._log("Stage 6: Building hierarchy...", "bold blue")

        hierarchy = await self.reducer.reduce(clusters, summaries)
        self._log(f"  Built hierarchy with depth {self.config.hierarchy_max_depth}")

        if self.checkpoint:
            self.checkpoint.save_sync("hierarchy", [hierarchy])

        # Package result
        elapsed = time.time() - start_time

        result = PipelineResult(
            records=records,
            summaries=summaries,
            clusters=clusters,
            hierarchy=hierarchy,
            metadata={
                "elapsed_seconds": round(elapsed, 2),
                "record_count": len(records),
                "summary_count": len(summaries),
                "cluster_count": len(clusters),
                "config": {
                    "summarizer": self.config.summarizer.model,
                    "embedder": self.config.embedder.model,
                    "clusterer": self.config.clusterer.algorithm,
                },
            },
        )

        self._log(f"\nCompleted in {elapsed:.1f}s", "bold green")

        return result

    async def _summarize_with_cache(self, records: list[Record]) -> list[Summary]:
        """Summarize records with caching."""
        summaries = []
        to_summarize = []
        to_summarize_indices = []

        # Check cache
        for i, record in enumerate(records):
            if self.cache:
                cache_key = f"sum_{record.content_hash()}"
                cached = self.cache.get(cache_key)
                if cached:
                    summaries.append(Summary.from_dict(cached))
                    continue

            to_summarize.append(record)
            to_summarize_indices.append(i)

        if to_summarize:
            # Process in batches
            batch_size = self.config.batch_size
            new_summaries = []

            for i in range(0, len(to_summarize), batch_size):
                batch = to_summarize[i:i + batch_size]
                batch_results = await self.summarizer.summarize(batch)
                new_summaries.extend(batch_results)

                # Cache results
                if self.cache:
                    for record, summary in zip(batch, batch_results):
                        cache_key = f"sum_{record.content_hash()}"
                        self.cache.put(cache_key, summary.to_dict())

            # Merge with cached results in correct order
            result = [None] * len(records)
            cached_idx = 0
            new_idx = 0

            for i in range(len(records)):
                if i in to_summarize_indices:
                    result[i] = new_summaries[new_idx]
                    new_idx += 1
                else:
                    result[i] = summaries[cached_idx]
                    cached_idx += 1

            summaries = [s for s in result if s is not None]

        return summaries

    async def _embed_with_cache(self, summaries: list[Summary]) -> list[Summary]:
        """Embed summaries with caching."""
        to_embed = []
        to_embed_indices = []

        # Check cache
        for i, summary in enumerate(summaries):
            if self.cache:
                cache_key = f"emb_{summary.record_id}"
                cached = self.cache.get(cache_key)
                if cached:
                    summary.embedding = cached
                    continue

            to_embed.append(summary)
            to_embed_indices.append(i)

        if to_embed:
            # Embed in batches
            texts = [s.summary for s in to_embed]
            batch_size = self.config.embedder.batch_size

            all_embeddings = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                batch_embeddings = await self.embedder.embed_texts(batch)
                all_embeddings.extend(batch_embeddings)

            # Assign embeddings and cache
            for summary, embedding in zip(to_embed, all_embeddings):
                summary.embedding = embedding
                if self.cache:
                    cache_key = f"emb_{summary.record_id}"
                    self.cache.put(cache_key, embedding)

        return summaries

    async def run_streaming(
        self,
        _source: str | Path,
        _batch_size: int | None = None,
    ):
        """
        Run pipeline on large files with streaming.

        Processes records in batches to manage memory.

        Note: Not yet implemented. Parameters are prefixed with underscore
        to indicate they are unused pending implementation.
        """
        raise NotImplementedError("Streaming mode not yet implemented")


def create_pipeline(
    config_path: str | Path | None = None,
    **overrides: Any,
) -> Pipeline:
    """
    Create a pipeline from a config file or with overrides.

    Args:
        config_path: Path to YAML config file.
        **overrides: Override specific config values.

    Returns:
        Configured Pipeline instance.
    """
    if config_path:
        config = PipelineConfig.from_yaml(config_path)
    else:
        config = PipelineConfig()

    # Apply overrides
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)

    return Pipeline(config=config)
