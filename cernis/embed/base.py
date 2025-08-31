"""Abstract base class for embedders."""

from abc import ABC, abstractmethod

from cernis.core.types import Summary


class BaseEmbedder(ABC):
    """Abstract interface for embedding generators."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""
        ...

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors.
        """
        ...

    async def embed_summaries(self, summaries: list[Summary]) -> list[Summary]:
        """
        Add embeddings to summaries.

        Args:
            summaries: List of summaries to embed.

        Returns:
            Same summaries with embeddings attached.
        """
        texts = [s.summary for s in summaries]
        embeddings = await self.embed_texts(texts)

        for summary, embedding in zip(summaries, embeddings):
            summary.embedding = embedding

        return summaries
