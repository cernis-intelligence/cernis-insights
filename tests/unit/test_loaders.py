"""Tests for data loaders."""

import json
import pytest
from pathlib import Path
import tempfile

from cernis.ingest.json_loader import JSONLoader, CSVLoader


class TestJSONLoader:
    def test_load_json_array(self, tmp_path):
        """Test loading JSON array of records."""
        data = [
            {"id": "1", "content": "First record"},
            {"id": "2", "content": "Second record"},
        ]
        file_path = tmp_path / "test.json"
        file_path.write_text(json.dumps(data))

        loader = JSONLoader()
        records = loader.load(str(file_path))

        assert len(records) == 2
        assert records[0].id == "1"
        assert records[0].content == "First record"

    def test_load_jsonl(self, tmp_path, sample_jsonl_content):
        """Test loading JSONL file."""
        file_path = tmp_path / "test.jsonl"
        file_path.write_text(sample_jsonl_content)

        loader = JSONLoader()
        records = loader.load(str(file_path))

        assert len(records) == 3
        assert records[0].id == "1"
        assert "billing" in records[0].content

    def test_load_wrapped_json(self, tmp_path):
        """Test loading JSON with records wrapper."""
        data = {
            "records": [
                {"content": "Record 1"},
                {"content": "Record 2"},
            ]
        }
        file_path = tmp_path / "test.json"
        file_path.write_text(json.dumps(data))

        loader = JSONLoader()
        records = loader.load(str(file_path))

        assert len(records) == 2

    def test_load_conversation_messages(self, tmp_path):
        """Test loading conversation with messages field."""
        data = [
            {
                "id": "conv-1",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there!"},
                ],
            }
        ]
        file_path = tmp_path / "test.json"
        file_path.write_text(json.dumps(data))

        loader = JSONLoader()
        records = loader.load(str(file_path))

        assert len(records) == 1
        assert "user: Hello" in records[0].content
        assert "assistant: Hi there!" in records[0].content

    def test_custom_field_names(self, tmp_path):
        """Test loading with custom field names."""
        data = [
            {"uuid": "123", "text": "Custom content", "extra": "metadata"},
        ]
        file_path = tmp_path / "test.json"
        file_path.write_text(json.dumps(data))

        loader = JSONLoader(
            content_field="text",
            id_field="uuid",
            metadata_fields=["extra"],
        )
        records = loader.load(str(file_path))

        assert len(records) == 1
        assert records[0].id == "123"
        assert records[0].content == "Custom content"
        assert records[0].metadata["extra"] == "metadata"

    def test_file_not_found(self):
        """Test error on missing file."""
        loader = JSONLoader()
        with pytest.raises(Exception):
            loader.load("/nonexistent/path.json")

    def test_invalid_json(self, tmp_path):
        """Test error on invalid JSON."""
        file_path = tmp_path / "invalid.json"
        file_path.write_text("not valid json {")

        loader = JSONLoader()
        with pytest.raises(Exception):
            loader.load(str(file_path))


class TestCSVLoader:
    def test_load_csv(self, tmp_path):
        """Test loading CSV file."""
        csv_content = "id,content,category\n1,First record,A\n2,Second record,B"
        file_path = tmp_path / "test.csv"
        file_path.write_text(csv_content)

        loader = CSVLoader()
        records = loader.load(str(file_path))

        assert len(records) == 2
        assert records[0].id == "1"
        assert records[0].content == "First record"
        assert records[0].metadata["category"] == "A"

    def test_csv_custom_columns(self, tmp_path):
        """Test CSV with custom column names."""
        csv_content = "uuid,text\nabc,Hello world\ndef,Goodbye world"
        file_path = tmp_path / "test.csv"
        file_path.write_text(csv_content)

        loader = CSVLoader(content_column="text", id_column="uuid")
        records = loader.load(str(file_path))

        assert len(records) == 2
        assert records[0].id == "abc"
        assert records[0].content == "Hello world"

    def test_csv_missing_content(self, tmp_path):
        """Test CSV with missing content column skips rows."""
        csv_content = "id,content\n1,\n2,Has content"
        file_path = tmp_path / "test.csv"
        file_path.write_text(csv_content)

        loader = CSVLoader()
        records = loader.load(str(file_path))

        # Should skip row with empty content
        assert len(records) == 1
        assert records[0].content == "Has content"
