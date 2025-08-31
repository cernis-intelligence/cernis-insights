"""Checkpoint management for pipeline state."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import aiofiles

from cernis.core.types import Cluster, Record, Summary


class CheckpointManager:
    """Save and restore pipeline state for fault tolerance."""

    STAGES = ["records", "summaries", "embeddings", "clusters", "hierarchy"]

    def __init__(
        self,
        checkpoint_dir: str = "./.cernis_checkpoints",
        run_id: str | None = None,
    ):
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to store checkpoints.
            run_id: Unique identifier for this run. Auto-generated if None.
        """
        import uuid

        self.checkpoint_dir = Path(checkpoint_dir)
        self.run_id = run_id or str(uuid.uuid4())[:8]
        self.run_dir = self.checkpoint_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def _stage_path(self, stage: str) -> Path:
        """Get file path for a checkpoint stage."""
        return self.run_dir / f"{stage}.jsonl"

    async def save(self, stage: str, data: list[Any]) -> None:
        """
        Save checkpoint for a pipeline stage.

        Args:
            stage: Stage name (records, summaries, embeddings, clusters, hierarchy).
            data: List of dataclass instances to save.
        """
        path = self._stage_path(stage)

        async with aiofiles.open(path, mode="w") as f:
            for item in data:
                if hasattr(item, "to_dict"):
                    line = json.dumps(item.to_dict(), default=str)
                elif hasattr(item, "__dataclass_fields__"):
                    line = json.dumps(asdict(item), default=str)
                else:
                    line = json.dumps(item, default=str)
                await f.write(line + "\n")

    def save_sync(self, stage: str, data: list[Any]) -> None:
        """Synchronous version of save."""
        path = self._stage_path(stage)

        with open(path, "w") as f:
            for item in data:
                if hasattr(item, "to_dict"):
                    line = json.dumps(item.to_dict(), default=str)
                elif hasattr(item, "__dataclass_fields__"):
                    line = json.dumps(asdict(item), default=str)
                else:
                    line = json.dumps(item, default=str)
                f.write(line + "\n")

    async def load(self, stage: str) -> list[Any] | None:
        """
        Load checkpoint for a pipeline stage.

        Returns:
            List of items, or None if checkpoint doesn't exist.
        """
        path = self._stage_path(stage)

        if not path.exists():
            return None

        items = []
        async with aiofiles.open(path, mode="r") as f:
            async for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                items.append(data)

        return items

    def load_sync(self, stage: str) -> list[Any] | None:
        """Synchronous version of load."""
        path = self._stage_path(stage)

        if not path.exists():
            return None

        items = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                items.append(data)

        return items

    def load_records(self) -> list[Record] | None:
        """Load records from checkpoint."""
        data = self.load_sync("records")
        if data is None:
            return None
        return [Record.from_dict(d) for d in data]

    def load_summaries(self) -> list[Summary] | None:
        """Load summaries from checkpoint."""
        data = self.load_sync("summaries")
        if data is None:
            return None
        return [Summary.from_dict(d) for d in data]

    def load_clusters(self) -> list[Cluster] | None:
        """Load clusters from checkpoint."""
        data = self.load_sync("clusters")
        if data is None:
            return None
        return [Cluster.from_dict(d) for d in data]

    def resume_from(self) -> str | None:
        """
        Determine which stage to resume from.

        Returns the latest completed stage, or None if no checkpoints exist.
        """
        for stage in reversed(self.STAGES):
            path = self._stage_path(stage)
            if path.exists() and path.stat().st_size > 0:
                return stage
        return None

    def has_checkpoint(self, stage: str) -> bool:
        """Check if a checkpoint exists for a stage."""
        path = self._stage_path(stage)
        return path.exists() and path.stat().st_size > 0

    def clear(self) -> None:
        """Clear all checkpoints for this run."""
        for stage in self.STAGES:
            path = self._stage_path(stage)
            if path.exists():
                path.unlink()

    def clear_all(self) -> None:
        """Clear all checkpoints in the checkpoint directory."""
        import shutil

        if self.checkpoint_dir.exists():
            shutil.rmtree(self.checkpoint_dir)
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def list_runs(self) -> list[str]:
        """List all run IDs with checkpoints."""
        if not self.checkpoint_dir.exists():
            return []
        return [d.name for d in self.checkpoint_dir.iterdir() if d.is_dir()]

    def status(self) -> dict[str, bool]:
        """Get status of all checkpoint stages."""
        return {stage: self.has_checkpoint(stage) for stage in self.STAGES}
