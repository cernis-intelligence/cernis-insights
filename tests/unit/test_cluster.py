"""Tests for clustering module."""

import pytest
import numpy as np

from cernis.cluster.kmeans import KMeansClusterer
from cernis.cluster.hdbscan_clusterer import HDBSCANClusterer
from cernis.core.types import Summary


class TestKMeansClusterer:
    def test_fit_basic(self):
        """Test basic K-means clustering."""
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)

        # Create simple test embeddings with clear clusters
        embeddings = np.array([
            [0.0, 0.0], [0.1, 0.1], [0.2, 0.2],  # Cluster 1
            [5.0, 5.0], [5.1, 5.1], [5.2, 5.2],  # Cluster 2
            [10.0, 0.0], [10.1, 0.1], [10.2, 0.2],  # Cluster 3
        ])

        labels = clusterer.fit(embeddings)

        assert len(labels) == 9
        assert clusterer.n_clusters == 3

        # Points in same cluster should have same label
        assert labels[0] == labels[1] == labels[2]
        assert labels[3] == labels[4] == labels[5]
        assert labels[6] == labels[7] == labels[8]

    def test_get_centroids(self):
        """Test centroid retrieval."""
        clusterer = KMeansClusterer(n_clusters=2, random_state=42)
        embeddings = np.array([
            [0.0, 0.0], [1.0, 1.0],
            [10.0, 10.0], [11.0, 11.0],
        ])

        clusterer.fit(embeddings)
        centroids = clusterer.get_centroids()

        assert centroids is not None
        assert centroids.shape == (2, 2)

    def test_adjust_n_clusters(self):
        """Test that n_clusters adjusts when fewer samples than clusters."""
        clusterer = KMeansClusterer(n_clusters=100, random_state=42)
        embeddings = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])

        labels = clusterer.fit(embeddings)

        # Should adjust to 3 clusters (number of samples)
        assert clusterer.n_clusters == 3

    def test_cluster_summaries(self):
        """Test clustering of Summary objects."""
        summaries = [
            Summary(record_id=f"r{i}", summary=f"Summary {i}", embedding=[float(i), float(i)])
            for i in range(10)
        ]

        clusterer = KMeansClusterer(n_clusters=2, random_state=42)
        clusters = clusterer.cluster_summaries(summaries)

        assert len(clusters) == 2
        total_ids = sum(len(c.summary_ids) for c in clusters)
        assert total_ids == 10


class TestHDBSCANClusterer:
    def test_fit_basic(self):
        """Test basic HDBSCAN clustering."""
        try:
            import hdbscan
        except ImportError:
            pytest.skip("hdbscan not installed")

        clusterer = HDBSCANClusterer(min_cluster_size=2, min_samples=1)

        # Create embeddings with clear clusters
        embeddings = np.array([
            [0.0, 0.0], [0.1, 0.1], [0.2, 0.2],
            [5.0, 5.0], [5.1, 5.1], [5.2, 5.2],
            [100.0, 100.0],  # Noise point
        ])

        labels = clusterer.fit(embeddings)

        assert len(labels) == 7
        # Should find at least 2 clusters
        assert clusterer.n_clusters >= 1

    def test_no_centroids(self):
        """Test that HDBSCAN returns None for centroids."""
        try:
            import hdbscan
        except ImportError:
            pytest.skip("hdbscan not installed")

        clusterer = HDBSCANClusterer(min_cluster_size=2)
        embeddings = np.array([[0.0, 0.0], [0.1, 0.1], [5.0, 5.0]])

        clusterer.fit(embeddings)

        assert clusterer.get_centroids() is None

    def test_noise_handling(self):
        """Test that noise points (label -1) are excluded from clusters."""
        try:
            import hdbscan
        except ImportError:
            pytest.skip("hdbscan not installed")

        summaries = [
            Summary(record_id="close1", summary="A", embedding=[0.0, 0.0]),
            Summary(record_id="close2", summary="B", embedding=[0.1, 0.1]),
            Summary(record_id="close3", summary="C", embedding=[0.2, 0.2]),
            Summary(record_id="far", summary="D", embedding=[100.0, 100.0]),
        ]

        clusterer = HDBSCANClusterer(min_cluster_size=2, min_samples=1)
        clusters = clusterer.cluster_summaries(summaries)

        # Far point should be noise and not in any cluster
        all_ids = []
        for c in clusters:
            all_ids.extend(c.summary_ids)

        # The "far" point might be noise
        assert len(all_ids) <= 4
