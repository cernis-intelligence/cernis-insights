"""Cluster label generation using LLMs."""

from __future__ import annotations

import asyncio
import os
from typing import Any

from cernis.core.types import Cluster, Summary


LABEL_PROMPT = """Based on these summaries from a cluster, provide:
1. A short, descriptive label (2-5 words) that captures the main theme
2. A one-sentence description of what this cluster represents

Summaries from this cluster:
{summaries}

Respond in this exact format:
LABEL: <your label here>
DESCRIPTION: <your description here>
"""


class ClusterLabeler:
    """Generate descriptive labels for clusters using LLMs."""

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        max_samples_per_cluster: int = 10,
        max_concurrent: int = 10,
    ):
        """
        Initialize cluster labeler.

        Args:
            provider: LLM provider ('openai' or 'anthropic').
            model: Model to use for labeling.
            api_key: API key (uses env vars by default).
            max_samples_per_cluster: Max summaries to send for labeling.
            max_concurrent: Max concurrent API calls.
        """
        self.provider = provider
        self.model = model
        self.max_samples = max_samples_per_cluster
        self.max_concurrent = max_concurrent

        if provider == "openai":
            from openai import AsyncOpenAI

            api_key = api_key or os.environ.get("OPENAI_API_KEY")
            self.client = AsyncOpenAI(api_key=api_key)
        elif provider == "anthropic":
            from anthropic import AsyncAnthropic

            api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            self.client = AsyncAnthropic(api_key=api_key)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    async def _label_one(
        self,
        cluster: Cluster,
        summaries_map: dict[str, Summary],
    ) -> Cluster:
        """Generate label for a single cluster."""
        # Get sample summaries
        sample_ids = cluster.summary_ids[: self.max_samples]
        sample_texts = []
        for sid in sample_ids:
            if sid in summaries_map:
                sample_texts.append(f"- {summaries_map[sid].summary}")

        if not sample_texts:
            return cluster

        prompt = LABEL_PROMPT.format(summaries="\n".join(sample_texts))

        try:
            if self.provider == "openai":
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=150,
                    temperature=0.0,
                )
                content = response.choices[0].message.content or ""
            else:  # anthropic
                response = await self.client.messages.create(
                    model=self.model,
                    max_tokens=150,
                    messages=[{"role": "user", "content": prompt}],
                )
                content = response.content[0].text if response.content else ""

            # Parse response
            label, description = self._parse_response(content)
            cluster.label = label
            cluster.description = description

        except Exception as e:
            # Keep default label on error
            cluster.description = f"[Labeling failed: {e}]"

        return cluster

    def _parse_response(self, content: str) -> tuple[str, str]:
        """Parse the label and description from LLM response."""
        label = "Unlabeled"
        description = ""

        for line in content.strip().split("\n"):
            line = line.strip()
            if line.upper().startswith("LABEL:"):
                label = line[6:].strip()
            elif line.upper().startswith("DESCRIPTION:"):
                description = line[12:].strip()

        return label, description

    async def label_clusters(
        self,
        clusters: list[Cluster],
        summaries: list[Summary],
    ) -> list[Cluster]:
        """
        Generate labels for all clusters.

        Args:
            clusters: List of clusters to label.
            summaries: All summaries (for looking up by ID).

        Returns:
            Same clusters with labels and descriptions added.
        """
        # Build lookup map
        summaries_map = {s.record_id: s for s in summaries}

        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def bounded_label(cluster: Cluster) -> Cluster:
            async with semaphore:
                return await self._label_one(cluster, summaries_map)

        tasks = [bounded_label(c) for c in clusters]
        labeled = await asyncio.gather(*tasks)

        return list(labeled)


class SimpleLabeler:
    """Generate labels without LLM calls (keyword extraction)."""

    def __init__(self, max_keywords: int = 3):
        self.max_keywords = max_keywords

    def label_clusters(
        self,
        clusters: list[Cluster],
        summaries: list[Summary],
    ) -> list[Cluster]:
        """Generate simple labels based on common words."""
        from collections import Counter
        import re

        summaries_map = {s.record_id: s for s in summaries}

        # Common stop words to ignore
        stop_words = {
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
            "of", "with", "by", "from", "as", "is", "was", "are", "were", "been",
            "be", "have", "has", "had", "do", "does", "did", "will", "would",
            "could", "should", "may", "might", "must", "shall", "can", "need",
            "this", "that", "these", "those", "i", "you", "he", "she", "it",
            "we", "they", "what", "which", "who", "whom", "where", "when", "why",
            "how", "user", "assistant", "request", "asked", "about", "help",
        }

        for cluster in clusters:
            # Collect all words from summaries in this cluster
            words = []
            for sid in cluster.summary_ids:
                if sid in summaries_map:
                    text = summaries_map[sid].summary.lower()
                    # Extract words
                    for word in re.findall(r"\b[a-z]{3,}\b", text):
                        if word not in stop_words:
                            words.append(word)

            if words:
                # Get most common words
                common = Counter(words).most_common(self.max_keywords)
                keywords = [word for word, _ in common]
                cluster.label = " / ".join(keywords).title()
                cluster.description = f"Cluster containing {cluster.count} records about: {', '.join(keywords)}"
            else:
                cluster.label = f"Cluster ({cluster.count} records)"

        return clusters
