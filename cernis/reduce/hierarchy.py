"""Hierarchical cluster reduction."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from cernis.core.types import Cluster, Summary
from cernis.cluster.labeler import ClusterLabeler, SimpleLabeler


class HierarchyReducer:
    """Build hierarchical cluster tree through iterative merging."""

    def __init__(
        self,
        max_depth: int = 3,
        target_clusters_per_level: int = 10,
        min_cluster_size: int = 5,
        use_llm_labels: bool = True,
        labeler: ClusterLabeler | SimpleLabeler | None = None,
    ):
        """
        Initialize hierarchy reducer.

        Args:
            max_depth: Maximum depth of hierarchy tree.
            target_clusters_per_level: Target number of clusters at each level.
            min_cluster_size: Minimum size to keep a cluster.
            use_llm_labels: Whether to use LLM for labeling.
            labeler: Custom labeler instance.
        """
        self.max_depth = max_depth
        self.target_clusters = target_clusters_per_level
        self.min_cluster_size = min_cluster_size
        self.use_llm_labels = use_llm_labels
        self.labeler = labeler

    async def reduce(
        self,
        clusters: list[Cluster],
        summaries: list[Summary],
    ) -> Cluster:
        """
        Build hierarchical cluster tree.

        Args:
            clusters: Flat list of clusters from initial clustering.
            summaries: All summaries (for labeling).

        Returns:
            Root cluster with children forming the hierarchy.
        """
        if not clusters:
            return Cluster(label="Root", description="No clusters found")

        # Filter small clusters
        valid_clusters = [c for c in clusters if c.count >= self.min_cluster_size]

        if not valid_clusters:
            valid_clusters = clusters  # Keep all if filtering removes everything

        # Build hierarchy recursively
        hierarchy = await self._build_level(
            valid_clusters, summaries, depth=0
        )

        return hierarchy

    async def _build_level(
        self,
        clusters: list[Cluster],
        summaries: list[Summary],
        depth: int,
    ) -> Cluster:
        """Build one level of the hierarchy."""
        # Base case: reached max depth or few enough clusters
        if depth >= self.max_depth or len(clusters) <= self.target_clusters:
            # Label the clusters at this level
            labeled = await self._label_clusters(clusters, summaries)

            root = Cluster(
                label="All Topics" if depth == 0 else "Subtopics",
                description=f"Contains {sum(c.count for c in labeled)} records across {len(labeled)} clusters",
                children=labeled,
            )
            return root

        # Merge clusters to reduce count
        merged = self._merge_clusters(clusters)

        # Recursively build next level
        children = []
        for parent_cluster, child_clusters in merged:
            if len(child_clusters) > 1:
                # Recursively reduce children
                subtree = await self._build_level(
                    child_clusters, summaries, depth + 1
                )
                parent_cluster.children = subtree.children
            children.append(parent_cluster)

        # Label this level
        labeled_children = await self._label_clusters(children, summaries)

        root = Cluster(
            label="All Topics" if depth == 0 else "Subtopics",
            description=f"Contains {sum(c.count for c in labeled_children)} records",
            children=labeled_children,
        )
        return root

    def _merge_clusters(
        self, clusters: list[Cluster]
    ) -> list[tuple[Cluster, list[Cluster]]]:
        """
        Merge similar clusters based on centroids.

        Returns list of (parent_cluster, child_clusters) tuples.
        """
        if len(clusters) <= self.target_clusters:
            return [(c, [c]) for c in clusters]

        # Get centroids (use mean of summary IDs hash as fallback)
        centroids = []
        for c in clusters:
            if c.centroid:
                centroids.append(c.centroid)
            else:
                # Fallback: use hash-based pseudo-embedding
                hash_val = hash(tuple(sorted(c.summary_ids)))
                pseudo = [float((hash_val >> i) & 0xFF) / 255.0 for i in range(16)]
                centroids.append(pseudo)

        centroids_array = np.array(centroids)

        # Agglomerative clustering to merge
        n_clusters = min(self.target_clusters, len(clusters))
        agg = AgglomerativeClustering(n_clusters=n_clusters)
        labels = agg.fit_predict(centroids_array)

        # Group clusters by merged label
        groups: dict[int, list[Cluster]] = {}
        for cluster, label in zip(clusters, labels):
            if label not in groups:
                groups[label] = []
            groups[label].append(cluster)

        # Create parent clusters
        result = []
        for group_label, group_clusters in groups.items():
            # Merge all summary IDs
            all_ids = []
            for c in group_clusters:
                all_ids.extend(c.summary_ids)

            # Calculate merged centroid
            group_centroids = [c.centroid for c in group_clusters if c.centroid]
            merged_centroid = None
            if group_centroids:
                merged_centroid = np.mean(group_centroids, axis=0).tolist()

            parent = Cluster(
                label=f"Group {group_label}",
                summary_ids=all_ids,
                centroid=merged_centroid,
                children=group_clusters,
            )

            # Set parent references
            for c in group_clusters:
                c.parent_id = parent.id

            result.append((parent, group_clusters))

        return result

    async def _label_clusters(
        self,
        clusters: list[Cluster],
        summaries: list[Summary],
    ) -> list[Cluster]:
        """Label clusters using configured labeler."""
        if not clusters:
            return clusters

        if self.labeler:
            if isinstance(self.labeler, SimpleLabeler):
                return self.labeler.label_clusters(clusters, summaries)
            else:
                return await self.labeler.label_clusters(clusters, summaries)

        if self.use_llm_labels:
            try:
                labeler = ClusterLabeler()
                return await labeler.label_clusters(clusters, summaries)
            except Exception:
                # Fallback to simple labeler
                simple = SimpleLabeler()
                return simple.label_clusters(clusters, summaries)
        else:
            simple = SimpleLabeler()
            return simple.label_clusters(clusters, summaries)
