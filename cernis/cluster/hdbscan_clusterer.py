"""HDBSCAN clustering implementation."""

from __future__ import annotations

import numpy as np

from cernis.cluster.base import BaseClusterer


class HDBSCANClusterer(BaseClusterer):
    """HDBSCAN clustering with automatic cluster detection."""

    def __init__(
        self,
        min_cluster_size: int = 10,
        min_samples: int = 5,
        metric: str = "euclidean",
        cluster_selection_method: str = "eom",
    ):
        """
        Initialize HDBSCAN clusterer.

        Args:
            min_cluster_size: Minimum size for a cluster.
            min_samples: Minimum samples in neighborhood.
            metric: Distance metric to use.
            cluster_selection_method: 'eom' or 'leaf'.
        """
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.metric = metric
        self.cluster_selection_method = cluster_selection_method

        self._model = None
        self._n_clusters = 0
        self._labels: np.ndarray | None = None

    @property
    def n_clusters(self) -> int:
        return self._n_clusters

    def fit(self, embeddings: np.ndarray) -> np.ndarray:
        """Fit HDBSCAN and return cluster labels."""
        try:
            import hdbscan
        except ImportError:
            raise ImportError(
                "hdbscan not installed. Install with: pip install hdbscan"
            )

        self._model = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric=self.metric,
            cluster_selection_method=self.cluster_selection_method,
        )

        self._labels = self._model.fit_predict(embeddings)

        # Count actual clusters (excluding noise labeled as -1)
        unique_labels = set(self._labels)
        unique_labels.discard(-1)
        self._n_clusters = len(unique_labels)

        return self._labels

    def get_centroids(self) -> np.ndarray | None:
        """HDBSCAN doesn't have traditional centroids, return None."""
        return None

    @property
    def labels(self) -> np.ndarray | None:
        """Return the cluster labels from last fit."""
        return self._labels

    @property
    def probabilities(self) -> np.ndarray | None:
        """Return cluster membership probabilities."""
        if self._model is not None and hasattr(self._model, "probabilities_"):
            return self._model.probabilities_
        return None
