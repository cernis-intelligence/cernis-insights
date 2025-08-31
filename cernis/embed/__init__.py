"""Embedding module."""

from cernis.embed.base import BaseEmbedder
from cernis.embed.openai import OpenAIEmbedder, LocalEmbedder

__all__ = ["BaseEmbedder", "OpenAIEmbedder", "LocalEmbedder"]
