"""Pytest configuration and fixtures."""

import pytest
from cernis.core.types import Record, Summary, Cluster


@pytest.fixture
def sample_records():
    """Sample records for testing."""
    return [
        Record(
            id="rec-1",
            content="User asked about billing issues with their subscription. Agent resolved by applying a discount.",
        ),
        Record(
            id="rec-2",
            content="Customer reported a bug in the mobile app where the login button was unresponsive.",
        ),
        Record(
            id="rec-3",
            content="User requested help with exporting data from their account to CSV format.",
        ),
        Record(
            id="rec-4",
            content="Support ticket about password reset not working. Agent walked through manual reset process.",
        ),
        Record(
            id="rec-5",
            content="Feature request for dark mode in the web application. Logged for product team review.",
        ),
    ]


@pytest.fixture
def sample_summaries():
    """Sample summaries for testing."""
    return [
        Summary(
            record_id="rec-1",
            summary="Billing issue resolved with discount application",
            embedding=[0.1, 0.2, 0.3, 0.4] * 4,
            extracted={"outcome": "success", "topic": "billing"},
        ),
        Summary(
            record_id="rec-2",
            summary="Mobile app login bug reported",
            embedding=[0.5, 0.6, 0.7, 0.8] * 4,
            extracted={"outcome": "logged", "topic": "bug"},
        ),
        Summary(
            record_id="rec-3",
            summary="Data export to CSV requested",
            embedding=[0.2, 0.3, 0.4, 0.5] * 4,
            extracted={"outcome": "success", "topic": "feature"},
        ),
    ]


@pytest.fixture
def sample_clusters():
    """Sample clusters for testing."""
    return [
        Cluster(
            id="clust-1",
            label="Billing Issues",
            description="Issues related to billing and payments",
            summary_ids=["rec-1", "rec-4"],
        ),
        Cluster(
            id="clust-2",
            label="Technical Bugs",
            description="Bug reports and technical issues",
            summary_ids=["rec-2"],
        ),
        Cluster(
            id="clust-3",
            label="Feature Requests",
            description="New feature suggestions",
            summary_ids=["rec-3", "rec-5"],
        ),
    ]


@pytest.fixture
def sample_text_with_pii():
    """Sample text containing PII for testing."""
    return """
    Hi, my name is John Smith and my email is john.smith@example.com.
    You can reach me at 555-123-4567 or my backup number 1-800-555-0199.
    My SSN is 123-45-6789 and my credit card is 4111-1111-1111-1111.
    I'm connecting from IP 192.168.1.100.
    """


@pytest.fixture
def sample_jsonl_content():
    """Sample JSONL content for testing."""
    return """{"id": "1", "content": "First conversation about billing"}
{"id": "2", "content": "Second conversation about support"}
{"id": "3", "content": "Third conversation about features"}
"""
