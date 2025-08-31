"""Tests for privacy module."""

import pytest
from cernis.privacy.pii import PIIStripper
from cernis.privacy.threshold import ThresholdEnforcer
from cernis.core.types import Cluster


class TestPIIStripper:
    def test_strip_email(self):
        stripper = PIIStripper()
        text = "Contact me at john@example.com for more info"
        result = stripper.strip(text)
        assert "john@example.com" not in result
        assert "[EMAIL]" in result

    def test_strip_phone(self):
        stripper = PIIStripper()
        text = "Call me at 555-123-4567"
        result = stripper.strip(text)
        assert "555-123-4567" not in result
        assert "[PHONE]" in result

    def test_strip_ssn(self):
        stripper = PIIStripper()
        text = "SSN: 123-45-6789"
        result = stripper.strip(text)
        assert "123-45-6789" not in result
        assert "[SSN]" in result

    def test_strip_credit_card(self):
        stripper = PIIStripper()
        text = "Card: 4111-1111-1111-1111"
        result = stripper.strip(text)
        assert "4111-1111-1111-1111" not in result
        assert "[CREDIT_CARD]" in result

    def test_strip_ip_address(self):
        stripper = PIIStripper()
        text = "IP: 192.168.1.100"
        result = stripper.strip(text)
        assert "192.168.1.100" not in result
        assert "[IP_ADDRESS]" in result

    def test_strip_multiple_pii(self, sample_text_with_pii):
        stripper = PIIStripper()
        result = stripper.strip(sample_text_with_pii)

        assert "john.smith@example.com" not in result
        assert "555-123-4567" not in result
        assert "123-45-6789" not in result
        assert "4111-1111-1111-1111" not in result

    def test_no_pii(self):
        stripper = PIIStripper()
        text = "This is a normal sentence without any PII"
        result = stripper.strip(text)
        assert result == text

    def test_detect_pii(self):
        stripper = PIIStripper()
        text = "Email: test@example.com, Phone: 555-123-4567"
        findings = stripper.detect(text)

        assert len(findings) >= 2
        types = [f["type"] for f in findings]
        assert "email" in types
        assert "phone" in types

    def test_has_pii(self):
        stripper = PIIStripper()
        assert stripper.has_pii("Contact: test@email.com")
        assert not stripper.has_pii("No personal info here")

    def test_custom_pii_types(self):
        stripper = PIIStripper(pii_types=["email"])
        text = "Email: test@example.com, Phone: 555-123-4567"
        result = stripper.strip(text)

        assert "[EMAIL]" in result
        # Phone should not be stripped
        assert "555-123-4567" in result

    def test_batch_strip(self):
        stripper = PIIStripper()
        texts = [
            "Email: a@b.com",
            "Phone: 555-111-2222",
            "Normal text",
        ]
        results = stripper.strip_batch(texts)

        assert "[EMAIL]" in results[0]
        assert "[PHONE]" in results[1]
        assert results[2] == "Normal text"


class TestThresholdEnforcer:
    def test_filter_small_clusters(self):
        clusters = [
            Cluster(label="Large", summary_ids=["s" + str(i) for i in range(15)]),
            Cluster(label="Small", summary_ids=["s1", "s2"]),
            Cluster(label="Medium", summary_ids=["s" + str(i) for i in range(10)]),
        ]

        enforcer = ThresholdEnforcer(min_size=10, merge_small=False)
        result = enforcer.filter(clusters)

        assert len(result) == 2
        labels = [c.label for c in result]
        assert "Large" in labels
        assert "Medium" in labels
        assert "Small" not in labels

    def test_merge_small_clusters(self):
        clusters = [
            Cluster(label="Large", summary_ids=["s" + str(i) for i in range(15)]),
            Cluster(label="Small1", summary_ids=["s1"]),
            Cluster(label="Small2", summary_ids=["s2", "s3"]),
        ]

        enforcer = ThresholdEnforcer(min_size=10, merge_small=True)
        result = enforcer.filter(clusters)

        # Should have Large + merged "Other"
        assert len(result) == 2
        labels = [c.label for c in result]
        assert "Large" in labels
        assert any("Other" in label or "Miscellaneous" in label for label in labels)

        # Other should contain merged small clusters
        other = next(c for c in result if "Other" in c.label or "Miscellaneous" in c.label)
        assert other.count == 3  # s1, s2, s3

    def test_get_stats(self):
        clusters = [
            Cluster(label="Large", summary_ids=["s" + str(i) for i in range(20)]),
            Cluster(label="Medium", summary_ids=["s" + str(i) for i in range(10)]),
            Cluster(label="Small", summary_ids=["s1", "s2"]),
        ]

        enforcer = ThresholdEnforcer(min_size=10)
        stats = enforcer.get_stats(clusters)

        assert stats["total"] == 3
        assert stats["above_threshold"] == 2
        assert stats["below_threshold"] == 1
        assert stats["smallest"] == 2
        assert stats["largest"] == 20

    def test_empty_clusters(self):
        enforcer = ThresholdEnforcer(min_size=10)
        result = enforcer.filter([])
        assert result == []
