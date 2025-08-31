"""Abstract base class for data loaders."""

from abc import ABC, abstractmethod
from typing import AsyncIterator, Iterator

from cernis.core.types import Record


class BaseLoader(ABC):
    """Abstract interface for data loaders."""

    @abstractmethod
    def load(self, source: str) -> list[Record]:
        """Load all records from source synchronously."""
        ...

    @abstractmethod
    async def load_async(self, source: str) -> list[Record]:
        """Load all records from source asynchronously."""
        ...

    def load_iter(self, source: str) -> Iterator[Record]:
        """Load records as iterator (for large files). Default implementation."""
        return iter(self.load(source))

    async def load_stream(self, source: str) -> AsyncIterator[Record]:
        """Load records as async iterator. Default implementation."""
        records = await self.load_async(source)
        for record in records:
            yield record
