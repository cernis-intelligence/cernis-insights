"""HuggingFace Datasets loader."""

from __future__ import annotations

from typing import Any

from cernis.core.exceptions import IngestionError
from cernis.core.types import Record
from cernis.ingest.base import BaseLoader


class HuggingFaceLoader(BaseLoader):
    """
    Load records from HuggingFace datasets.

    Supports loading from the HuggingFace Hub or local dataset files.
    """

    def __init__(
        self,
        content_field: str = "content",
        id_field: str | None = "id",
        messages_field: str | None = "messages",
        metadata_fields: list[str] | None = None,
    ):
        """
        Initialize HuggingFace loader.

        Args:
            content_field: Field name containing the main text content.
            id_field: Field name for record ID (optional).
            messages_field: Field name for conversation messages (optional).
            metadata_fields: List of fields to include in metadata.
        """
        self.content_field = content_field
        self.id_field = id_field
        self.messages_field = messages_field
        self.metadata_fields = metadata_fields or []

    def _ensure_datasets(self):
        """Ensure datasets library is installed."""
        try:
            import datasets
            return datasets
        except ImportError:
            raise IngestionError(
                "HuggingFace datasets not installed. "
                "Install with: pip install cernis-insights[datasets]"
            )

    def load(
        self,
        source: str,
        split: str = "train",
        subset: str | None = None,
        streaming: bool = False,
        max_records: int | None = None,
        **kwargs,
    ) -> list[Record]:
        """
        Load records from a HuggingFace dataset.

        Args:
            source: Dataset name on HuggingFace Hub (e.g., "lmsys/lmsys-chat-1m")
                   or path to local dataset.
            split: Dataset split to load ("train", "test", "validation").
            subset: Dataset subset/config name if applicable.
            streaming: Whether to use streaming mode (memory efficient).
            max_records: Maximum number of records to load.
            **kwargs: Additional arguments passed to load_dataset().

        Returns:
            List of Record objects.
        """
        datasets = self._ensure_datasets()

        try:
            # Load dataset
            load_kwargs = {"split": split, **kwargs}
            if subset:
                load_kwargs["name"] = subset
            if streaming:
                load_kwargs["streaming"] = True

            dataset = datasets.load_dataset(source, **load_kwargs)

            records = []
            iterator = iter(dataset) if streaming else dataset

            for i, row in enumerate(iterator):
                if max_records and i >= max_records:
                    break

                record = self._parse_row(row, i)
                records.append(record)

            return records

        except Exception as e:
            raise IngestionError(f"Failed to load HuggingFace dataset '{source}': {e}")

    async def load_async(self, source: str, **kwargs) -> list[Record]:
        """Load dataset asynchronously (uses sync implementation)."""
        return self.load(source, **kwargs)

    def _parse_row(self, row: dict[str, Any], index: int) -> Record:
        """Parse a single row from the dataset."""
        # Get ID
        record_id = None
        if self.id_field and self.id_field in row:
            record_id = str(row[self.id_field])

        # Get content
        content = ""
        if self.content_field in row:
            content = str(row[self.content_field])
        elif self.messages_field and self.messages_field in row:
            messages = row[self.messages_field]
            if isinstance(messages, list):
                content = self._messages_to_content(messages)

        if not content:
            # Try common field names
            for field in ["text", "content", "input", "prompt", "conversation"]:
                if field in row:
                    content = str(row[field])
                    break

        # Get messages
        messages = []
        if self.messages_field and self.messages_field in row:
            messages = row[self.messages_field]
            if not isinstance(messages, list):
                messages = []

        # Get metadata
        metadata = {}
        for field in self.metadata_fields:
            if field in row:
                metadata[field] = row[field]

        # Include extra fields not explicitly mapped
        known_fields = {self.content_field, self.id_field, self.messages_field}
        known_fields.update(self.metadata_fields)
        for key, value in row.items():
            if key not in known_fields and key not in metadata:
                # Only include simple types in metadata
                if isinstance(value, (str, int, float, bool, type(None))):
                    metadata[key] = value

        kwargs = {
            "content": content,
            "metadata": metadata,
            "messages": messages,
        }
        if record_id:
            kwargs["id"] = record_id

        return Record(**kwargs)

    def _messages_to_content(self, messages: list[dict]) -> str:
        """Convert a list of messages to a single content string."""
        parts = []
        for msg in messages:
            role = msg.get("role", msg.get("from", "unknown"))
            content = msg.get("content", msg.get("value", msg.get("text", "")))
            if content:
                parts.append(f"{role}: {content}")
        return "\n\n".join(parts)

    @staticmethod
    def list_popular_datasets() -> list[dict[str, str]]:
        """List popular conversation/text datasets on HuggingFace."""
        return [
            {
                "name": "lmsys/lmsys-chat-1m",
                "description": "1M real conversations with 25 LLMs",
                "content_field": "conversation",
            },
            {
                "name": "allenai/WildChat-1M",
                "description": "1M ChatGPT conversations from real users",
                "content_field": "conversation",
            },
            {
                "name": "HuggingFaceH4/ultrachat_200k",
                "description": "200K multi-turn dialogues",
                "content_field": "messages",
            },
            {
                "name": "tatsu-lab/alpaca",
                "description": "52K instruction-following examples",
                "content_field": "text",
            },
            {
                "name": "databricks/databricks-dolly-15k",
                "description": "15K human-generated instruction-response pairs",
                "content_field": "response",
            },
            {
                "name": "OpenAssistant/oasst2",
                "description": "Open Assistant conversation trees",
                "content_field": "text",
            },
        ]


# Convenience function
def load_hf_dataset(
    name: str,
    content_field: str = "content",
    split: str = "train",
    max_records: int | None = None,
    **kwargs,
) -> list[Record]:
    """
    Convenience function to load a HuggingFace dataset.

    Args:
        name: Dataset name on HuggingFace Hub.
        content_field: Field containing the text content.
        split: Dataset split to load.
        max_records: Maximum records to load.
        **kwargs: Additional arguments.

    Returns:
        List of Record objects.

    Example:
        >>> records = load_hf_dataset(
        ...     "lmsys/lmsys-chat-1m",
        ...     content_field="conversation",
        ...     max_records=1000
        ... )
    """
    loader = HuggingFaceLoader(content_field=content_field)
    return loader.load(name, split=split, max_records=max_records, **kwargs)
