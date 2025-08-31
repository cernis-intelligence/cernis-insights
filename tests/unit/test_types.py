"""Tests for core types."""

import pytest
from cernis.core.types import Record, Summary, Cluster, PipelineResult


class TestRecord:
    def test_create_record(self):
        record = Record(content="Test content")
        assert record.content == "Test content"
        assert record.id is not None
        assert record.metadata == {}

    def test_record_with_id(self):
        record = Record(id="custom-id", content="Test")
        assert record.id == "custom-id"

    def test_record_to_dict(self):
        record = Record(id="test-1", content="Hello", metadata={"key": "value"})
        d = record.to_dict()
        assert d["id"] == "test-1"
        assert d["content"] == "Hello"
        assert d["metadata"]["key"] == "value"

    def test_record_from_dict(self):
        data = {"id": "rec-1", "content": "Test content", "metadata": {"a": 1}}
        record = Record.from_dict(data)
        assert record.id == "rec-1"
        assert record.content == "Test content"
        assert record.metadata["a"] == 1

    def test_content_hash(self):
        record1 = Record(content="Same content")
        record2 = Record(content="Same content")
        record3 = Record(content="Different content")

        assert record1.content_hash() == record2.content_hash()
        assert record1.content_hash() != record3.content_hash()


class TestSummary:
    def test_create_summary(self):
        summary = Summary(record_id="rec-1", summary="Test summary")
        assert summary.record_id == "rec-1"
        assert summary.summary == "Test summary"
        assert summary.embedding is None

    def test_summary_with_embedding(self):
        embedding = [0.1, 0.2, 0.3]
        summary = Summary(record_id="rec-1", summary="Test", embedding=embedding)
        assert summary.embedding == embedding

    def test_summary_to_dict(self):
        summary = Summary(
            record_id="rec-1",
            summary="Test",
            embedding=[0.1, 0.2],
            extracted={"topic": "test"},
        )
        d = summary.to_dict()
        assert d["record_id"] == "rec-1"
        assert d["embedding"] == [0.1, 0.2]
        assert d["extracted"]["topic"] == "test"


class TestCluster:
    def test_create_cluster(self):
        cluster = Cluster(label="Test Cluster")
        assert cluster.label == "Test Cluster"
        assert cluster.count == 0

    def test_cluster_with_summaries(self):
        cluster = Cluster(
            label="Test",
            summary_ids=["s1", "s2", "s3"],
        )
        assert cluster.count == 3

    def test_cluster_total_count(self):
        child1 = Cluster(label="Child 1", summary_ids=["s1", "s2"])
        child2 = Cluster(label="Child 2", summary_ids=["s3"])
        parent = Cluster(label="Parent", summary_ids=[], children=[child1, child2])

        assert parent.count == 0
        assert parent.total_count == 3

    def test_cluster_to_dict(self):
        cluster = Cluster(
            id="c1",
            label="Test",
            description="Description",
            summary_ids=["s1", "s2"],
        )
        d = cluster.to_dict()
        assert d["id"] == "c1"
        assert d["label"] == "Test"
        assert d["count"] == 2

    def test_cluster_from_dict(self):
        data = {
            "id": "c1",
            "label": "Test",
            "description": "Desc",
            "summary_ids": ["s1"],
            "children": [{"label": "Child", "summary_ids": ["s2"]}],
        }
        cluster = Cluster.from_dict(data)
        assert cluster.id == "c1"
        assert len(cluster.children) == 1
        assert cluster.children[0].label == "Child"


class TestPipelineResult:
    def test_create_result(self, sample_records, sample_summaries, sample_clusters):
        result = PipelineResult(
            records=sample_records,
            summaries=sample_summaries,
            clusters=sample_clusters,
        )
        assert len(result.records) == 5
        assert len(result.summaries) == 3
        assert len(result.clusters) == 3

    def test_top_clusters(self, sample_records, sample_summaries, sample_clusters):
        result = PipelineResult(
            records=sample_records,
            summaries=sample_summaries,
            clusters=sample_clusters,
        )
        top = result.top_clusters(2)
        assert len(top) == 2
        # Should be sorted by count
        assert top[0].count >= top[1].count

    def test_find_cluster(self, sample_records, sample_summaries, sample_clusters):
        result = PipelineResult(
            records=sample_records,
            summaries=sample_summaries,
            clusters=sample_clusters,
        )
        found = result.find_cluster("billing")
        assert len(found) == 1
        assert "Billing" in found[0].label
