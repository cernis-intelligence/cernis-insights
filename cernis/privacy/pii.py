"""PII detection and removal using regex patterns."""

from __future__ import annotations

import re
from typing import Any


class PIIStripper:
    """
    Detect and remove personally identifiable information from text.

    Uses regex patterns for common PII types.
    """

    # Regex patterns for common PII types
    PATTERNS = {
        "email": (
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
            "[EMAIL]",
        ),
        "phone": (
            r"\b(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b",
            "[PHONE]",
        ),
        "phone_intl": (
            r"\b\+[0-9]{1,3}[-.\s]?[0-9]{1,4}[-.\s]?[0-9]{1,4}[-.\s]?[0-9]{1,9}\b",
            "[PHONE]",
        ),
        "ssn": (
            r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b",
            "[SSN]",
        ),
        "credit_card": (
            r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
            "[CREDIT_CARD]",
        ),
        "ip_address": (
            r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b",
            "[IP_ADDRESS]",
        ),
        "ipv6": (
            r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b",
            "[IP_ADDRESS]",
        ),
        "date_of_birth": (
            r"\b(?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12][0-9]|3[01])[-/](?:19|20)\d{2}\b",
            "[DOB]",
        ),
        "url": (
            r"https?://[^\s<>\"{}|\\^`\[\]]+",
            "[URL]",
        ),
        "api_key": (
            r"\b(?:sk|pk|api|key|token|secret)[-_]?[a-zA-Z0-9]{20,}\b",
            "[API_KEY]",
        ),
        "aws_key": (
            r"\b(?:AKIA|ABIA|ACCA|ASIA)[0-9A-Z]{16}\b",
            "[AWS_KEY]",
        ),
        "jwt": (
            r"\beyJ[a-zA-Z0-9_-]*\.eyJ[a-zA-Z0-9_-]*\.[a-zA-Z0-9_-]*\b",
            "[JWT_TOKEN]",
        ),
        "uuid": (
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
            "[UUID]",
        ),
    }

    def __init__(
        self,
        pii_types: list[str] | None = None,
        custom_patterns: dict[str, tuple[str, str]] | None = None,
        redact_urls: bool = False,
        redact_uuids: bool = False,
    ):
        """
        Initialize PII stripper.

        Args:
            pii_types: List of PII types to detect. None means common types.
            custom_patterns: Additional regex patterns as {name: (pattern, replacement)}.
            redact_urls: Whether to redact URLs (disabled by default).
            redact_uuids: Whether to redact UUIDs (disabled by default).
        """
        # Default PII types (most common)
        default_types = [
            "email", "phone", "phone_intl", "ssn", "credit_card",
            "ip_address", "api_key", "aws_key", "jwt"
        ]

        if pii_types is None:
            pii_types = default_types

        # Optionally add url and uuid
        if redact_urls and "url" not in pii_types:
            pii_types.append("url")
        if redact_uuids and "uuid" not in pii_types:
            pii_types.append("uuid")

        self.pii_types = pii_types
        self.custom_patterns = custom_patterns or {}

        # Compile regex patterns
        self._compiled: dict[str, tuple[re.Pattern, str]] = {}
        for name, (pattern, replacement) in self.PATTERNS.items():
            if name in self.pii_types:
                self._compiled[name] = (re.compile(pattern, re.IGNORECASE), replacement)

        for name, (pattern, replacement) in self.custom_patterns.items():
            self._compiled[name] = (re.compile(pattern, re.IGNORECASE), replacement)

    def strip(self, text: str) -> str:
        """
        Remove all detected PII from text.

        Args:
            text: Input text that may contain PII.

        Returns:
            Text with PII replaced by placeholders.
        """
        if not text:
            return text

        result = text

        # Apply regex patterns
        for _, (pattern, replacement) in self._compiled.items():
            result = pattern.sub(replacement, result)

        return result

    def strip_batch(self, texts: list[str]) -> list[str]:
        """Strip PII from multiple texts."""
        return [self.strip(text) for text in texts]

    def detect(self, text: str) -> list[dict[str, Any]]:
        """
        Detect PII in text without removing it.

        Returns:
            List of detected PII items with type, start, end positions.
        """
        if not text:
            return []

        findings = []

        # Detect with regex
        for name, (pattern, _) in self._compiled.items():
            for match in pattern.finditer(text):
                findings.append(
                    {
                        "type": name,
                        "start": match.start(),
                        "end": match.end(),
                        "text": match.group(),
                    }
                )

        # Sort by position
        findings.sort(key=lambda x: x["start"])

        return findings

    def has_pii(self, text: str) -> bool:
        """Check if text contains any PII."""
        return len(self.detect(text)) > 0

    def get_pii_types(self, text: str) -> set[str]:
        """Get set of PII types found in text."""
        return {f["type"] for f in self.detect(text)}

    def add_pattern(self, name: str, pattern: str, replacement: str) -> None:
        """Add a custom pattern at runtime."""
        self._compiled[name] = (re.compile(pattern, re.IGNORECASE), replacement)
        self.pii_types.append(name)
