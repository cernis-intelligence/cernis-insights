"""Anthropic Claude-based summarizer."""

from __future__ import annotations

import asyncio
import os

from anthropic import AsyncAnthropic

from cernis.core.exceptions import SummarizationError
from cernis.core.types import Record, Summary
from cernis.summarize.base import BaseSummarizer, SummaryExtraction


STRUCTURED_SYSTEM_PROMPT = """You are a helpful assistant that summarizes interactions concisely while preserving key information and removing any personally identifiable information (names, emails, phone numbers, addresses, etc.)."""


class AnthropicSummarizer(BaseSummarizer):
    """Summarizer using Anthropic's Claude API with structured outputs."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        prompt: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 1024,
        max_concurrent: int = 10,
    ):
        """
        Initialize Anthropic summarizer with structured outputs.

        Args:
            model: Claude model to use.
            prompt: Custom summarization prompt.
            api_key: Anthropic API key (defaults to ANTHROPIC_API_KEY env var).
            max_tokens: Maximum tokens in response.
            max_concurrent: Maximum concurrent API calls.
        """
        super().__init__(prompt)
        self.model = model
        self.max_tokens = max_tokens
        self.max_concurrent = max_concurrent

        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise SummarizationError(
                "Anthropic API key not provided. Set ANTHROPIC_API_KEY environment variable."
            )
        self.client = AsyncAnthropic(api_key=api_key)

    async def _summarize_one(self, record: Record) -> Summary:
        """Summarize a single record using structured outputs."""
        prompt = self.format_prompt(record)

        try:
            response = await self.client.beta.messages.parse(
                model=self.model,
                max_tokens=self.max_tokens,
                betas=["structured-outputs-2025-11-13"],
                system=STRUCTURED_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                output_format=SummaryExtraction,
            )

            extraction: SummaryExtraction = response.parsed_output

            return Summary(
                record_id=record.id,
                summary=extraction.summary,
                extracted={
                    "intent": extraction.intent,
                    "topic": extraction.topic,
                    "outcome": extraction.outcome.value,
                    "sentiment": extraction.sentiment.value,
                    "key_points": extraction.key_points,
                },
            )

        except Exception as e:
            raise SummarizationError(f"Failed to summarize record {record.id}: {e}")

    async def summarize(self, records: list[Record]) -> list[Summary]:
        """Summarize a batch of records with concurrency control."""
        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def bounded_summarize(record: Record) -> Summary:
            async with semaphore:
                return await self._summarize_one(record)

        tasks = [bounded_summarize(record) for record in records]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        summaries = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                summaries.append(
                    Summary(
                        record_id=records[i].id,
                        summary=f"[Summarization failed: {result}]",
                        extracted={"error": str(result)},
                    )
                )
            else:
                summaries.append(result)

        return summaries
