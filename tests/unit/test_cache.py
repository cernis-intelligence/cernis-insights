"""Tests for caching module."""

import pytest
import time
from pathlib import Path

from cernis.storage.cache import DiskCache, MemoryCache


class TestDiskCache:
    def test_put_and_get(self, tmp_path):
        """Test basic put and get operations."""
        cache = DiskCache(cache_dir=str(tmp_path))

        cache.put("key1", {"data": "value1"})
        result = cache.get("key1")

        assert result == {"data": "value1"}

    def test_get_missing_key(self, tmp_path):
        """Test getting a non-existent key."""
        cache = DiskCache(cache_dir=str(tmp_path))

        result = cache.get("nonexistent")
        assert result is None

    def test_exists(self, tmp_path):
        """Test exists method."""
        cache = DiskCache(cache_dir=str(tmp_path))

        cache.put("exists", "value")

        assert cache.exists("exists")
        assert not cache.exists("not_exists")

    def test_delete(self, tmp_path):
        """Test delete method."""
        cache = DiskCache(cache_dir=str(tmp_path))

        cache.put("to_delete", "value")
        assert cache.exists("to_delete")

        deleted = cache.delete("to_delete")
        assert deleted
        assert not cache.exists("to_delete")

    def test_clear(self, tmp_path):
        """Test clear method."""
        cache = DiskCache(cache_dir=str(tmp_path))

        cache.put("key1", "value1")
        cache.put("key2", "value2")

        cache.clear()

        assert not cache.exists("key1")
        assert not cache.exists("key2")

    def test_ttl_expiry(self, tmp_path):
        """Test TTL expiration."""
        cache = DiskCache(cache_dir=str(tmp_path), default_ttl=1)

        cache.put("expiring", "value")
        assert cache.exists("expiring")

        # Wait for expiry
        time.sleep(1.1)

        result = cache.get("expiring")
        assert result is None

    def test_stats(self, tmp_path):
        """Test stats method."""
        cache = DiskCache(cache_dir=str(tmp_path))

        cache.put("key1", "value1")
        cache.put("key2", "value2" * 100)

        stats = cache.stats()

        assert stats["entries"] == 2
        assert stats["size_bytes"] > 0

    def test_batch_operations(self, tmp_path):
        """Test batch put and get."""
        cache = DiskCache(cache_dir=str(tmp_path))

        items = {"a": 1, "b": 2, "c": 3}
        cache.put_batch(items)

        result = cache.get_batch(["a", "b", "nonexistent"])

        assert result["a"] == 1
        assert result["b"] == 2
        assert "nonexistent" not in result


class TestMemoryCache:
    def test_put_and_get(self):
        """Test basic put and get operations."""
        cache = MemoryCache()

        cache.put("key1", {"data": "value1"})
        result = cache.get("key1")

        assert result == {"data": "value1"}

    def test_ttl_expiry(self):
        """Test TTL expiration."""
        cache = MemoryCache(default_ttl=1)

        cache.put("expiring", "value")
        assert cache.exists("expiring")

        time.sleep(1.1)

        result = cache.get("expiring")
        assert result is None

    def test_clear(self):
        """Test clear method."""
        cache = MemoryCache()

        cache.put("key1", "value1")
        cache.put("key2", "value2")

        cache.clear()

        assert not cache.exists("key1")
        assert not cache.exists("key2")
