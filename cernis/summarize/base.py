"""Abstract base class for summarizers."""

from abc import ABC, abstractmethod
import hashlib
from enum import Enum

from pydantic import BaseModel, Field

from cernis.core.types import Record, Summary


class Outcome(str, Enum):
    """Outcome of an interaction."""
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"
    UNKNOWN = "unknown"


class Sentiment(str, Enum):
    """Sentiment of an interaction."""
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class SummaryExtraction(BaseModel):
    """Structured extraction from an interaction summary."""

    summary: str = Field(
        description="A concise 2-3 sentence summary of the interaction"
    )
    intent: str = Field(
        description="What the user was trying to accomplish"
    )
    topic: str = Field(
        description="The main subject or category of the interaction"
    )
    outcome: Outcome = Field(
        description="How the interaction concluded"
    )
    sentiment: Sentiment = Field(
        default=Sentiment.NEUTRAL,
        description="The overall sentiment of the interaction"
    )
    key_points: list[str] = Field(
        default_factory=list,
        description="2-3 key points from the interaction"
    )


DEFAULT_SUMMARIZE_PROMPT = """Analyze this interaction and provide a concise summary.

Extract the following information:
1. **intent**: What was the user trying to accomplish?
2. **topic**: The main subject or category of this interaction
3. **outcome**: How did the interaction conclude? (success/partial/failure/unknown)
4. **key_points**: 2-3 bullet points of the most important information

Format your response as a brief paragraph (2-3 sentences) that captures the essence of this interaction.
Do NOT include any personally identifiable information (names, emails, phone numbers, etc.) in your summary.

Interaction:
{content}
"""


class BaseSummarizer(ABC):
    """Abstract interface for summarizers."""

    def __init__(self, prompt: str | None = None):
        """
        Initialize summarizer.

        Args:
            prompt: Custom summarization prompt. Use {content} as placeholder.
        """
        self.prompt = prompt or DEFAULT_SUMMARIZE_PROMPT

    @abstractmethod
    async def summarize(
        self,
        records: list[Record],
    ) -> list[Summary]:
        """
        Summarize a batch of records.

        Args:
            records: List of records to summarize.

        Returns:
            List of summaries, one per record.
        """
        ...

    async def summarize_one(self, record: Record) -> Summary:
        """Summarize a single record."""
        results = await self.summarize([record])
        return results[0]

    def get_cache_key(self, record: Record, prompt: str) -> str:
        """Generate a cache key for a record + prompt combination."""
        content = f"{prompt}:{record.content}"
        return hashlib.sha256(content.encode()).hexdigest()[:24]

    def format_prompt(self, record: Record) -> str:
        """Format the prompt with record content."""
        return self.prompt.format(content=record.content)
