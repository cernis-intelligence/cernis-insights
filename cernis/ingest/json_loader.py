"""JSON and JSONL file loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import aiofiles

from cernis.core.exceptions import IngestionError
from cernis.core.types import Record
from cernis.ingest.base import BaseLoader


class JSONLoader(BaseLoader):
    """Load records from JSON or JSONL files."""

    def __init__(
        self,
        content_field: str = "content",
        id_field: str | None = "id",
        metadata_fields: list[str] | None = None,
        messages_field: str | None = "messages",
    ):
        """
        Initialize JSON loader.

        Args:
            content_field: Field name containing the main text content.
                          If not found, will try to construct from messages.
            id_field: Field name for record ID (optional).
            metadata_fields: List of fields to include in metadata.
            messages_field: Field name for conversation messages (optional).
        """
        self.content_field = content_field
        self.id_field = id_field
        self.metadata_fields = metadata_fields or []
        self.messages_field = messages_field

    def _parse_record(self, data: dict[str, Any], index: int) -> Record:
        """Parse a single record from dictionary data."""
        # Get ID
        record_id = None
        if self.id_field and self.id_field in data:
            record_id = str(data[self.id_field])

        # Get content
        content = ""
        if self.content_field in data:
            content = str(data[self.content_field])
        elif self.messages_field and self.messages_field in data:
            # Construct content from messages
            messages = data[self.messages_field]
            if isinstance(messages, list):
                content = self._messages_to_content(messages)

        if not content:
            # Try to use the entire record as content
            content = json.dumps(data)

        # Get messages
        messages = []
        if self.messages_field and self.messages_field in data:
            messages = data[self.messages_field]
            if not isinstance(messages, list):
                messages = []

        # Get metadata
        metadata = {}
        for field in self.metadata_fields:
            if field in data:
                metadata[field] = data[field]

        # Include any extra fields not explicitly mapped
        known_fields = {self.content_field, self.id_field, self.messages_field}
        known_fields.update(self.metadata_fields)
        for key, value in data.items():
            if key not in known_fields and key not in metadata:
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
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if content:
                parts.append(f"{role}: {content}")
        return "\n\n".join(parts)

    def load(self, source: str) -> list[Record]:
        """Load records from JSON or JSONL file."""
        path = Path(source)

        if not path.exists():
            raise IngestionError(f"File not found: {source}")

        try:
            content = path.read_text(encoding="utf-8")
        except Exception as e:
            raise IngestionError(f"Failed to read file: {e}")

        return self._parse_content(content, path.suffix)

    async def load_async(self, source: str) -> list[Record]:
        """Load records asynchronously."""
        path = Path(source)

        if not path.exists():
            raise IngestionError(f"File not found: {source}")

        try:
            async with aiofiles.open(path, mode="r", encoding="utf-8") as f:
                content = await f.read()
        except Exception as e:
            raise IngestionError(f"Failed to read file: {e}")

        return self._parse_content(content, path.suffix)

    def _parse_content(self, content: str, suffix: str) -> list[Record]:
        """Parse content based on file type."""
        records = []

        try:
            if suffix in (".jsonl", ".ndjson"):
                # JSONL format: one JSON object per line
                for i, line in enumerate(content.strip().split("\n")):
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    records.append(self._parse_record(data, i))
            else:
                # Standard JSON format
                data = json.loads(content)

                if isinstance(data, list):
                    # Array of records
                    for i, item in enumerate(data):
                        if isinstance(item, dict):
                            records.append(self._parse_record(item, i))
                        else:
                            # Treat as content string
                            records.append(Record(content=str(item)))
                elif isinstance(data, dict):
                    # Single record or wrapped data
                    if "records" in data:
                        # Wrapped format: {"records": [...]}
                        for i, item in enumerate(data["records"]):
                            records.append(self._parse_record(item, i))
                    elif "data" in data:
                        # Alternative wrapped format: {"data": [...]}
                        for i, item in enumerate(data["data"]):
                            records.append(self._parse_record(item, i))
                    else:
                        # Single record
                        records.append(self._parse_record(data, 0))

        except json.JSONDecodeError as e:
            raise IngestionError(f"Invalid JSON: {e}")
        except Exception as e:
            raise IngestionError(f"Failed to parse records: {e}")

        return records


class CSVLoader(BaseLoader):
    """Load records from CSV files."""

    def __init__(
        self,
        content_column: str = "content",
        id_column: str | None = "id",
        delimiter: str = ",",
    ):
        self.content_column = content_column
        self.id_column = id_column
        self.delimiter = delimiter

    def load(self, source: str) -> list[Record]:
        """Load records from CSV file."""
        import csv

        path = Path(source)
        if not path.exists():
            raise IngestionError(f"File not found: {source}")

        records = []
        try:
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter=self.delimiter)
                for i, row in enumerate(reader):
                    content = row.get(self.content_column, "")
                    if not content:
                        continue

                    record_id = row.get(self.id_column) if self.id_column else None
                    metadata = {k: v for k, v in row.items() if k not in (self.content_column, self.id_column)}

                    kwargs = {"content": content, "metadata": metadata}
                    if record_id:
                        kwargs["id"] = record_id

                    records.append(Record(**kwargs))

        except Exception as e:
            raise IngestionError(f"Failed to parse CSV: {e}")

        return records

    async def load_async(self, source: str) -> list[Record]:
        """Load CSV asynchronously (uses sync implementation)."""
        return self.load(source)
