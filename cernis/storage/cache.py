"""Caching layer for pipeline results."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseCache(ABC):
    """Abstract interface for caching."""

    @abstractmethod
    def get(self, key: str) -> Any | None:
        """Get value from cache, or None if not found/expired."""
        ...

    @abstractmethod
    def put(self, key: str, value: Any, ttl: int | None = None) -> None:
        """Store value in cache with optional TTL in seconds."""
        ...

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if key exists and is not expired."""
        ...

    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete a key from cache. Returns True if deleted."""
        ...

    @abstractmethod
    def clear(self) -> None:
        """Clear all cached data."""
        ...


class DiskCache(BaseCache):
    """File-based cache for development and moderate scale."""

    def __init__(
        self,
        cache_dir: str = "./.cernis_cache",
        default_ttl: int | None = 86400,  # 24 hours
    ):
        """
        Initialize disk cache.

        Args:
            cache_dir: Directory to store cache files.
            default_ttl: Default time-to-live in seconds. None means no expiry.
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.default_ttl = default_ttl

    def _key_path(self, key: str) -> Path:
        """Get file path for a cache key."""
        # Sanitize key for filesystem
        safe_key = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
        return self.cache_dir / f"{safe_key}.json"

    def _meta_path(self, key: str) -> Path:
        """Get metadata file path for a cache key."""
        safe_key = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
        return self.cache_dir / f"{safe_key}.meta"

    def get(self, key: str) -> Any | None:
        """Get value from cache."""
        data_path = self._key_path(key)
        meta_path = self._meta_path(key)

        if not data_path.exists():
            return None

        # Check expiry
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                expires_at = meta.get("expires_at")
                if expires_at and time.time() > expires_at:
                    # Expired - clean up
                    self.delete(key)
                    return None
            except (json.JSONDecodeError, OSError):
                pass

        try:
            return json.loads(data_path.read_text())
        except (json.JSONDecodeError, OSError):
            return None

    def put(self, key: str, value: Any, ttl: int | None = None) -> None:
        """Store value in cache."""
        data_path = self._key_path(key)
        meta_path = self._meta_path(key)

        # Use default TTL if not specified
        if ttl is None:
            ttl = self.default_ttl

        try:
            data_path.write_text(json.dumps(value, default=str))

            # Write metadata
            meta = {"created_at": time.time()}
            if ttl:
                meta["expires_at"] = time.time() + ttl
            meta_path.write_text(json.dumps(meta))

        except (OSError, TypeError) as e:
            # Log but don't fail
            import warnings

            warnings.warn(f"Failed to cache key {key}: {e}")

    def exists(self, key: str) -> bool:
        """Check if key exists and is not expired."""
        return self.get(key) is not None

    def delete(self, key: str) -> bool:
        """Delete a key from cache."""
        data_path = self._key_path(key)
        meta_path = self._meta_path(key)

        deleted = False
        if data_path.exists():
            data_path.unlink()
            deleted = True
        if meta_path.exists():
            meta_path.unlink()

        return deleted

    def clear(self) -> None:
        """Clear all cached data."""
        for path in self.cache_dir.glob("*.json"):
            path.unlink()
        for path in self.cache_dir.glob("*.meta"):
            path.unlink()

    def get_batch(self, keys: list[str]) -> dict[str, Any]:
        """Get multiple values from cache."""
        result = {}
        for key in keys:
            value = self.get(key)
            if value is not None:
                result[key] = value
        return result

    def put_batch(self, items: dict[str, Any], ttl: int | None = None) -> None:
        """Store multiple values in cache."""
        for key, value in items.items():
            self.put(key, value, ttl)

    def stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        data_files = list(self.cache_dir.glob("*.json"))
        total_size = sum(f.stat().st_size for f in data_files)

        return {
            "entries": len(data_files),
            "size_bytes": total_size,
            "size_mb": round(total_size / (1024 * 1024), 2),
            "cache_dir": str(self.cache_dir),
        }


class MemoryCache(BaseCache):
    """In-memory cache for testing and small-scale usage."""

    def __init__(self, default_ttl: int | None = 3600):
        self.default_ttl = default_ttl
        self._cache: dict[str, tuple[Any, float | None]] = {}

    def get(self, key: str) -> Any | None:
        if key not in self._cache:
            return None

        value, expires_at = self._cache[key]
        if expires_at and time.time() > expires_at:
            del self._cache[key]
            return None

        return value

    def put(self, key: str, value: Any, ttl: int | None = None) -> None:
        if ttl is None:
            ttl = self.default_ttl

        expires_at = time.time() + ttl if ttl else None
        self._cache[key] = (value, expires_at)

    def exists(self, key: str) -> bool:
        return self.get(key) is not None

    def delete(self, key: str) -> bool:
        if key in self._cache:
            del self._cache[key]
            return True
        return False

    def clear(self) -> None:
        self._cache.clear()
