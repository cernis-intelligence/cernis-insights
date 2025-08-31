"""Minimum threshold enforcement for privacy."""

from __future__ import annotations

from cernis.core.types import Cluster


class ThresholdEnforcer:
    """
    Enforce minimum cluster size thresholds for privacy.

    Clusters below the threshold are either removed or merged
    to prevent identifying individuals through rare patterns.
    """

    def __init__(
        self,
        min_size: int = 10,
        merge_small: bool = True,
        other_label: str = "Other / Miscellaneous",
    ):
        """
        Initialize threshold enforcer.

        Args:
            min_size: Minimum number of records per cluster.
            merge_small: If True, merge small clusters into "Other".
                        If False, simply remove them.
            other_label: Label for the merged small clusters.
        """
        self.min_size = min_size
        self.merge_small = merge_small
        self.other_label = other_label

    def filter(self, clusters: list[Cluster]) -> list[Cluster]:
        """
        Filter clusters below minimum size.

        Args:
            clusters: List of clusters to filter.

        Returns:
            Filtered list with small clusters removed or merged.
        """
        if not clusters:
            return clusters

        large = []
        small = []

        for cluster in clusters:
            if cluster.count >= self.min_size:
                large.append(cluster)
            else:
                small.append(cluster)

        if not small:
            return large

        if self.merge_small:
            # Merge small clusters into "Other"
            all_small_ids = []
            for c in small:
                all_small_ids.extend(c.summary_ids)

            if all_small_ids:
                other = Cluster(
                    label=self.other_label,
                    description=f"Merged from {len(small)} small clusters below threshold",
                    summary_ids=all_small_ids,
                )
                large.append(other)

        return large

    def filter_hierarchy(self, root: Cluster) -> Cluster:
        """
        Filter a cluster hierarchy, removing small clusters at all levels.

        Args:
            root: Root of the cluster hierarchy.

        Returns:
            Filtered hierarchy.
        """
        # Process children recursively
        if root.children:
            filtered_children = []
            for child in root.children:
                filtered_child = self.filter_hierarchy(child)
                if filtered_child.count >= self.min_size or filtered_child.children:
                    filtered_children.append(filtered_child)

            root.children = self.filter(filtered_children) if filtered_children else []

        return root

    def get_stats(self, clusters: list[Cluster]) -> dict:
        """Get statistics about cluster sizes."""
        if not clusters:
            return {"total": 0, "above_threshold": 0, "below_threshold": 0}

        above = sum(1 for c in clusters if c.count >= self.min_size)
        below = len(clusters) - above

        return {
            "total": len(clusters),
            "above_threshold": above,
            "below_threshold": below,
            "threshold": self.min_size,
            "smallest": min(c.count for c in clusters),
            "largest": max(c.count for c in clusters),
        }
