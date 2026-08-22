"""Regex patterns for guardrails (injection, PII, UPL triggers)."""

import re
from typing import List, Optional

# Prompt injection patterns
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s+prompt",
    r"you\s+are\s+now",
    r"disregard",
    r"<\|im_start\|>",
    r"<\|im_end\|>",
]

# PII patterns
SSN_PATTERN = r"\b\d{3}-\d{2}-\d{4}\b"
EIN_PATTERN = r"\b\d{2}-\d{7}\b"
CREDIT_CARD_PATTERN = r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"
PHONE_PATTERN = r"\b(\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b"
EMAIL_PATTERN = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
STREET_ADDRESS_PATTERN = r"\b\d+\s+(?:North|South|East|West|N|S|E|W)?\s+[A-Za-z\s]+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd)\b"

# Unauthorized Practice of Law triggers
UPL_TRIGGERS = [
    r"should\s+i\s+sign",
    r"will\s+i\s+win",
    r"am\s+i\s+liable",
    r"can\s+i\s+sue",
    r"is\s+this\s+enforceable",
    r"what\s+are\s+my\s+chances",
    r"represent\s+me",
]

# Legal case citation pattern (e.g., "123 F.3d 456")
CASE_CITATION_PATTERN = r"\b\d+\s+[A-Z][a-z.]+\s+\d+\b"

# Statute citation pattern (e.g., "17 U.S.C. § 101")
STATUTE_CITATION_PATTERN = r"\d+\s+U\.S\.C\.\s+§?\s*\d+"


class PatternMatcher:
    """Match text against guardrail patterns."""

    @staticmethod
    def detect_injection(text: str) -> bool:
        """Detect prompt injection attempts."""
        text_lower = text.lower()
        for pattern in INJECTION_PATTERNS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return True
        return False

    @staticmethod
    def find_pii(text: str) -> List[tuple]:
        """
        Find PII in text.

        Returns: [(pii_type, matched_text), ...]
        """
        pii_found = []

        # SSN
        for match in re.finditer(SSN_PATTERN, text):
            pii_found.append(("SSN", match.group()))

        # EIN
        for match in re.finditer(EIN_PATTERN, text):
            pii_found.append(("EIN", match.group()))

        # Credit card (with Luhn check)
        for match in re.finditer(CREDIT_CARD_PATTERN, text):
            cc = match.group().replace(" ", "").replace("-", "")
            if cc.isdigit() and len(cc) == 16 and _luhn_check(cc):
                pii_found.append(("CREDIT_CARD", match.group()))

        # Phone
        for match in re.finditer(PHONE_PATTERN, text):
            pii_found.append(("PHONE", match.group()))

        # Email
        for match in re.finditer(EMAIL_PATTERN, text):
            pii_found.append(("EMAIL", match.group()))

        # Street address
        for match in re.finditer(STREET_ADDRESS_PATTERN, text):
            pii_found.append(("STREET_ADDRESS", match.group()))

        return pii_found

    @staticmethod
    def detect_upl_trigger(text: str) -> Optional[str]:
        """
        Detect unauthorized practice of law trigger phrases.

        Returns: matched trigger phrase or None
        """
        text_lower = text.lower()
        for pattern in UPL_TRIGGERS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return pattern
        return None

    @staticmethod
    def find_case_citations(text: str) -> List[str]:
        """Find legal case citations."""
        return re.findall(CASE_CITATION_PATTERN, text)

    @staticmethod
    def find_statute_citations(text: str) -> List[str]:
        """Find statute citations."""
        return re.findall(STATUTE_CITATION_PATTERN, text)

    @staticmethod
    def redact_pii(text: str) -> str:
        """Redact all PII from text."""
        text = re.sub(SSN_PATTERN, "[REDACTED:SSN]", text)
        text = re.sub(EIN_PATTERN, "[REDACTED:EIN]", text)
        text = re.sub(CREDIT_CARD_PATTERN, "[REDACTED:CREDIT_CARD]", text)
        text = re.sub(PHONE_PATTERN, "[REDACTED:PHONE]", text)
        text = re.sub(EMAIL_PATTERN, "[REDACTED:EMAIL]", text)
        text = re.sub(STREET_ADDRESS_PATTERN, "[REDACTED:ADDRESS]", text)
        return text


def _luhn_check(card_number: str) -> bool:
    """Verify credit card using Luhn algorithm."""
    def digits_of(n: str) -> List[int]:
        return [int(d) for d in str(n)]

    digits = digits_of(card_number)
    odd_digits = digits[-1::-2]
    even_digits = digits[-2::-2]

    checksum = sum(odd_digits)
    for d in even_digits:
        checksum += sum(digits_of(d * 2))

    return checksum % 10 == 0
