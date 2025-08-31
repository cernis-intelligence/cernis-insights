"""Abstract base class for clustering algorithms."""

from abc import ABC, abstractmethod

import numpy as np

from cernis.core.types import Cluster, Summary


class BaseClusterer(ABC):
    """Abstract interface for clustering algorithms."""

    @abstractmethod
    def fit(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Fit the clusterer and return cluster labels.

        Args:
            embeddings: Array of shape (n_samples, n_features).

        Returns:
            Array of cluster labels, shape (n_samples,).
            Label -1 indicates noise (for algorithms like HDBSCAN).
        """
        ...

    @abstractmethod
    def get_centroids(self) -> np.ndarray | None:
        """
        Return cluster centroids if available.

        Returns:
            Array of shape (n_clusters, n_features) or None.
        """
        ...

    @property
    @abstractmethod
    def n_clusters(self) -> int:
        """Return the number of clusters found."""
        ...

    def cluster_summaries(self, summaries: list[Summary]) -> list[Cluster]:
        """
        Cluster a list of summaries.

        Args:
            summaries: List of summaries with embeddings.

        Returns:
            List of Cluster objects.
        """
        # Extract embeddings
        embeddings = []
        valid_indices = []
        for i, s in enumerate(summaries):
            if s.embedding is not None:
                embeddings.append(s.embedding)
                valid_indices.append(i)

        if not embeddings:
            return []

        embeddings_array = np.array(embeddings)
        labels = self.fit(embeddings_array)
        centroids = self.get_centroids()

        # Group summaries by cluster
        cluster_map: dict[int, list[str]] = {}
        for idx, label in enumerate(labels):
            if label == -1:
                continue  # Skip noise
            original_idx = valid_indices[idx]
            summary = summaries[original_idx]
            if label not in cluster_map:
                cluster_map[label] = []
            cluster_map[label].append(summary.record_id)

        # Create Cluster objects
        clusters = []
        for label, summary_ids in sorted(cluster_map.items()):
            centroid = centroids[label].tolist() if centroids is not None else None
            cluster = Cluster(
                label=f"Cluster {label}",  # Will be relabeled by ClusterLabeler
                summary_ids=summary_ids,
                centroid=centroid,
            )
            clusters.append(cluster)

        return clusters
