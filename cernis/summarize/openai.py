"""OpenAI-based summarizer."""

from __future__ import annotations

import asyncio
import os

from openai import AsyncOpenAI

from cernis.core.exceptions import SummarizationError
from cernis.core.types import Record, Summary
from cernis.summarize.base import BaseSummarizer, SummaryExtraction


STRUCTURED_SYSTEM_PROMPT = """You are a helpful assistant that summarizes interactions concisely while preserving key information and removing any personally identifiable information (names, emails, phone numbers, addresses, etc.)."""


class OpenAISummarizer(BaseSummarizer):
    """Summarizer using OpenAI's API with structured outputs."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        prompt: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 1024,
        max_concurrent: int = 10,
    ):
        """
        Initialize OpenAI summarizer with structured outputs.

        Args:
            model: OpenAI model to use.
            prompt: Custom summarization prompt.
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var).
            max_tokens: Maximum tokens in response.
            max_concurrent: Maximum concurrent API calls.
        """
        super().__init__(prompt)
        self.model = model
        self.max_tokens = max_tokens
        self.max_concurrent = max_concurrent

        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SummarizationError(
                "OpenAI API key not provided. Set OPENAI_API_KEY environment variable."
            )
        self.client = AsyncOpenAI(api_key=api_key)

    async def _summarize_one(self, record: Record) -> Summary:
        """Summarize a single record using structured outputs."""
        prompt = self.format_prompt(record)

        try:
            response = await self.client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "system", "content": STRUCTURED_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=self.max_tokens,
                response_format=SummaryExtraction,
            )

            extraction: SummaryExtraction = response.choices[0].message.parsed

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
