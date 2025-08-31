"""Unit tests for summarization module."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from cernis.core.types import Record, Summary
from cernis.summarize.base import (
    BaseSummarizer,
    SummaryExtraction,
    Outcome,
    Sentiment,
    DEFAULT_SUMMARIZE_PROMPT,
)


class TestSummaryExtraction:
    """Tests for the SummaryExtraction Pydantic model."""

    def test_create_extraction(self):
        """Test creating a valid SummaryExtraction."""
        extraction = SummaryExtraction(
            summary="Test summary",
            intent="Test intent",
            topic="Test topic",
            outcome=Outcome.SUCCESS,
            sentiment=Sentiment.POSITIVE,
            key_points=["Point 1", "Point 2"],
        )

        assert extraction.summary == "Test summary"
        assert extraction.intent == "Test intent"
        assert extraction.topic == "Test topic"
        assert extraction.outcome == Outcome.SUCCESS
        assert extraction.sentiment == Sentiment.POSITIVE
        assert len(extraction.key_points) == 2

    def test_extraction_defaults(self):
        """Test SummaryExtraction with defaults."""
        extraction = SummaryExtraction(
            summary="Test",
            intent="Test intent",
            topic="Test topic",
            outcome=Outcome.UNKNOWN,
        )

        assert extraction.sentiment == Sentiment.NEUTRAL
        assert extraction.key_points == []

    def test_outcome_enum_values(self):
        """Test Outcome enum values."""
        assert Outcome.SUCCESS.value == "success"
        assert Outcome.PARTIAL.value == "partial"
        assert Outcome.FAILURE.value == "failure"
        assert Outcome.UNKNOWN.value == "unknown"

    def test_sentiment_enum_values(self):
        """Test Sentiment enum values."""
        assert Sentiment.POSITIVE.value == "positive"
        assert Sentiment.NEUTRAL.value == "neutral"
        assert Sentiment.NEGATIVE.value == "negative"

    def test_extraction_to_dict(self):
        """Test SummaryExtraction model_dump()."""
        extraction = SummaryExtraction(
            summary="Test summary",
            intent="Test intent",
            topic="Test topic",
            outcome=Outcome.SUCCESS,
        )

        data = extraction.model_dump()
        assert data["summary"] == "Test summary"
        assert data["outcome"] == Outcome.SUCCESS


class TestBaseSummarizer:
    """Tests for BaseSummarizer functionality."""

    def test_default_prompt(self):
        """Test that default prompt is properly formatted."""
        assert "{content}" in DEFAULT_SUMMARIZE_PROMPT
        assert "summary" in DEFAULT_SUMMARIZE_PROMPT.lower()

    def test_get_cache_key(self):
        """Test cache key generation is deterministic."""

        class MockSummarizer(BaseSummarizer):
            async def _summarize_one(self, record):
                pass

            async def summarize(self, records):
                return []

        summarizer = MockSummarizer()
        prompt = "Test prompt: {content}"

        record1 = Record(id="test-1", content="Hello world")
        record2 = Record(id="test-2", content="Hello world")
        record3 = Record(id="test-1", content="Different content")

        key1 = summarizer.get_cache_key(record1, prompt)
        key2 = summarizer.get_cache_key(record2, prompt)
        key3 = summarizer.get_cache_key(record3, prompt)

        # Same content should produce same key (content-based hashing)
        assert key1 == key2
        # Different content should produce different key
        assert key1 != key3

    def test_format_prompt_with_content(self):
        """Test prompt formatting with record content."""

        class MockSummarizer(BaseSummarizer):
            async def _summarize_one(self, record):
                pass

            async def summarize(self, records):
                return []

        summarizer = MockSummarizer()
        record = Record(id="test", content="This is the test content")

        formatted = summarizer.format_prompt(record)
        assert "This is the test content" in formatted

    def test_custom_prompt(self):
        """Test using a custom prompt template."""

        class MockSummarizer(BaseSummarizer):
            async def _summarize_one(self, record):
                pass

            async def summarize(self, records):
                return []

        custom_prompt = "Summarize this: {content}"
        summarizer = MockSummarizer(prompt=custom_prompt)
        record = Record(id="test", content="Test content")

        formatted = summarizer.format_prompt(record)
        assert formatted == "Summarize this: Test content"


class TestOpenAISummarizer:
    """Tests for OpenAI summarizer (mocked)."""

    @pytest.mark.asyncio
    async def test_summarize_one_structure(self):
        """Test that summarize returns proper Summary structure."""
        with patch("cernis.summarize.openai.AsyncOpenAI") as mock_client:
            # Mock the parse response
            mock_extraction = MagicMock()
            mock_extraction.summary = "Test summary"
            mock_extraction.intent = "Test intent"
            mock_extraction.topic = "Test topic"
            mock_extraction.outcome = MagicMock(value="success")
            mock_extraction.sentiment = MagicMock(value="neutral")
            mock_extraction.key_points = ["Point 1"]

            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.parsed = mock_extraction

            mock_instance = mock_client.return_value
            mock_instance.beta.chat.completions.parse = AsyncMock(
                return_value=mock_response
            )

            from cernis.summarize.openai import OpenAISummarizer

            with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
                summarizer = OpenAISummarizer()

            record = Record(id="test-1", content="Test content")
            summary = await summarizer._summarize_one(record)

            assert summary.record_id == "test-1"
            assert summary.summary == "Test summary"
            assert summary.extracted["intent"] == "Test intent"
            assert summary.extracted["topic"] == "Test topic"
            assert summary.extracted["outcome"] == "success"


class TestAnthropicSummarizer:
    """Tests for Anthropic summarizer (mocked)."""

    @pytest.mark.asyncio
    async def test_summarize_one_structure(self):
        """Test that summarize returns proper Summary structure."""
        with patch("cernis.summarize.anthropic.AsyncAnthropic") as mock_client:
            # Mock the parse response
            mock_extraction = MagicMock()
            mock_extraction.summary = "Test summary"
            mock_extraction.intent = "Test intent"
            mock_extraction.topic = "Test topic"
            mock_extraction.outcome = MagicMock(value="success")
            mock_extraction.sentiment = MagicMock(value="positive")
            mock_extraction.key_points = ["Point 1", "Point 2"]

            mock_response = MagicMock()
            mock_response.parsed_output = mock_extraction

            mock_instance = mock_client.return_value
            mock_instance.beta.messages.parse = AsyncMock(return_value=mock_response)

            from cernis.summarize.anthropic import AnthropicSummarizer

            with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}):
                summarizer = AnthropicSummarizer()

            record = Record(id="test-1", content="Test content")
            summary = await summarizer._summarize_one(record)

            assert summary.record_id == "test-1"
            assert summary.summary == "Test summary"
            assert summary.extracted["intent"] == "Test intent"
            assert summary.extracted["sentiment"] == "positive"
            assert len(summary.extracted["key_points"]) == 2
