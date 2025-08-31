"""Core data types for cernis-insights pipeline."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any


@dataclass
class Record:
    """Raw input record (conversation, log, feedback, etc.)."""

    content: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # Optional: structured messages for conversation data
    messages: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.created_at, str):
            self.created_at = datetime.fromisoformat(self.created_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "messages": self.messages,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Record:
        return cls(
            id=data.get("id", str(uuid.uuid4())),
            content=data.get("content", ""),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", datetime.now(timezone.utc)),
            messages=data.get("messages", []),
        )

    def content_hash(self) -> str:
        """Generate hash for caching purposes."""
        import hashlib
        return hashlib.sha256(self.content.encode()).hexdigest()[:16]


@dataclass
class Summary:
    """Summarized record with optional embedding."""

    record_id: str
    summary: str
    embedding: list[float] | None = None
    extracted: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "summary": self.summary,
            "embedding": self.embedding,
            "extracted": self.extracted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Summary:
        return cls(
            record_id=data["record_id"],
            summary=data["summary"],
            embedding=data.get("embedding"),
            extracted=data.get("extracted", {}),
        )


@dataclass
class Cluster:
    """Group of similar summaries."""

    label: str
    description: str = ""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    summary_ids: list[str] = field(default_factory=list)
    centroid: list[float] | None = None
    parent_id: str | None = None
    children: list[Cluster] = field(default_factory=list)

    @property
    def count(self) -> int:
        """Number of summaries in this cluster."""
        return len(self.summary_ids)

    @property
    def total_count(self) -> int:
        """Total count including all descendants."""
        total = self.count
        for child in self.children:
            total += child.total_count
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "summary_ids": self.summary_ids,
            "centroid": self.centroid,
            "parent_id": self.parent_id,
            "children": [c.to_dict() for c in self.children],
            "count": self.count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Cluster:
        children = [cls.from_dict(c) for c in data.get("children", [])]
        return cls(
            id=data.get("id", str(uuid.uuid4())),
            label=data["label"],
            description=data.get("description", ""),
            summary_ids=data.get("summary_ids", []),
            centroid=data.get("centroid"),
            parent_id=data.get("parent_id"),
            children=children,
        )


@dataclass
class PipelineResult:
    """Complete pipeline output."""

    records: list[Record]
    summaries: list[Summary]
    clusters: list[Cluster]
    hierarchy: Cluster | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def print_hierarchy(self, max_depth: int = 3) -> None:
        """Pretty print cluster hierarchy to console."""
        from rich.console import Console
        from rich.tree import Tree

        console = Console()

        if self.hierarchy is None:
            console.print("[yellow]No hierarchy available[/yellow]")
            return

        def add_node(tree: Tree, cluster: Cluster, depth: int = 0):
            if depth >= max_depth:
                if cluster.children:
                    tree.add(f"[dim]... {len(cluster.children)} more clusters[/dim]")
                return

            for child in cluster.children:
                label = f"[bold]{child.label}[/bold] ({child.total_count:,} records)"
                branch = tree.add(label)
                add_node(branch, child, depth + 1)

        root_label = f"[bold blue]Clusters[/bold blue] ({len(self.records):,} records)"
        tree = Tree(root_label)
        add_node(tree, self.hierarchy)
        console.print(tree)

    def export(self, path: str, format: str = "json") -> None:
        """Export results to file."""
        data = {
            "metadata": self.metadata,
            "record_count": len(self.records),
            "summary_count": len(self.summaries),
            "cluster_count": len(self.clusters),
            "clusters": [c.to_dict() for c in self.clusters],
            "hierarchy": self.hierarchy.to_dict() if self.hierarchy else None,
        }

        if format == "json":
            with open(path, "w") as f:
                json.dump(data, f, indent=2, default=str)
        else:
            raise ValueError(f"Unsupported export format: {format}")

    def top_clusters(self, n: int = 10) -> list[Cluster]:
        """Return top N clusters by size."""
        return sorted(self.clusters, key=lambda c: c.count, reverse=True)[:n]

    def find_cluster(self, label_contains: str) -> list[Cluster]:
        """Find clusters whose label contains the given string."""
        label_lower = label_contains.lower()
        return [c for c in self.clusters if label_lower in c.label.lower()]
