"""K-means clustering implementation."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from cernis.cluster.base import BaseClusterer


class KMeansClusterer(BaseClusterer):
    """K-means clustering with fixed number of clusters."""

    def __init__(
        self,
        n_clusters: int = 50,
        random_state: int = 42,
        n_init: int = 10,
        max_iter: int = 300,
    ):
        """
        Initialize K-means clusterer.

        Args:
            n_clusters: Number of clusters to form.
            random_state: Random seed for reproducibility.
            n_init: Number of initializations to run.
            max_iter: Maximum iterations per run.
        """
        self._n_clusters = n_clusters
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter

        self._model: KMeans | None = None
        self._centroids: np.ndarray | None = None

    @property
    def n_clusters(self) -> int:
        if self._model is not None:
            return self._model.n_clusters
        return self._n_clusters

    def fit(self, embeddings: np.ndarray) -> np.ndarray:
        """Fit K-means and return cluster labels."""
        # Adjust n_clusters if we have fewer samples
        actual_n_clusters = min(self._n_clusters, len(embeddings))

        self._model = KMeans(
            n_clusters=actual_n_clusters,
            random_state=self.random_state,
            n_init=self.n_init,
            max_iter=self.max_iter,
        )

        labels = self._model.fit_predict(embeddings)
        self._centroids = self._model.cluster_centers_

        return labels

    def get_centroids(self) -> np.ndarray | None:
        return self._centroids

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Predict cluster labels for new embeddings."""
        if self._model is None:
            raise ValueError("Clusterer not fitted. Call fit() first.")
        return self._model.predict(embeddings)
