"""OpenAI embedding generator."""

from __future__ import annotations

import os
from typing import Literal

from openai import AsyncOpenAI

from cernis.core.exceptions import EmbeddingError
from cernis.embed.base import BaseEmbedder


# Known dimensions for OpenAI models
MODEL_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbedder(BaseEmbedder):
    """Embedder using OpenAI's embedding API."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        batch_size: int = 100,
        dimensions: int | None = None,
    ):
        """
        Initialize OpenAI embedder.

        Args:
            model: OpenAI embedding model to use.
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var).
            batch_size: Number of texts to embed per API call.
            dimensions: Override embedding dimensions (for text-embedding-3 models).
        """
        self.model = model
        self.batch_size = batch_size
        self._dimensions = dimensions

        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EmbeddingError(
                "OpenAI API key not provided. Set OPENAI_API_KEY environment variable."
            )
        self.client = AsyncOpenAI(api_key=api_key)

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        if self._dimensions:
            return self._dimensions
        return MODEL_DIMENSIONS.get(self.model, 1536)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        if not texts:
            return []

        all_embeddings = []

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]

            try:
                kwargs = {
                    "model": self.model,
                    "input": batch,
                }

                # Add dimensions parameter for text-embedding-3 models
                if self._dimensions and "text-embedding-3" in self.model:
                    kwargs["dimensions"] = self._dimensions

                response = await self.client.embeddings.create(**kwargs)

                # Sort by index to ensure correct order
                sorted_data = sorted(response.data, key=lambda x: x.index)
                batch_embeddings = [item.embedding for item in sorted_data]
                all_embeddings.extend(batch_embeddings)

            except Exception as e:
                raise EmbeddingError(f"Failed to generate embeddings: {e}")

        return all_embeddings


class LocalEmbedder(BaseEmbedder):
    """Embedder using local sentence-transformers models."""

    def __init__(
        self,
        model: str = "all-MiniLM-L6-v2",
        device: str | None = None,
    ):
        """
        Initialize local embedder.

        Args:
            model: Sentence-transformers model name.
            device: Device to use ('cpu', 'cuda', 'mps').
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise EmbeddingError(
                "sentence-transformers not installed. Install with: pip install cernis-insights[local]"
            )

        self.model_name = model
        self._model = SentenceTransformer(model, device=device)
        self._dimension = self._model.get_sentence_embedding_dimension()

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings locally."""
        if not texts:
            return []

        # sentence-transformers is synchronous, but we wrap it
        embeddings = self._model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()
