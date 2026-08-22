"""Input guardrails (§7.1): 5 rails run in order, first block wins."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from legal_rag.guardrails.patterns import PatternMatcher
from legal_rag.logging import get_logger

log = get_logger(__name__)


class RailAction(str, Enum):
    """Action to take when a guardrail is triggered."""

    ALLOW = "allow"
    BLOCK = "block"
    REWRITE = "rewrite"


@dataclass
class RailDecision:
    """Decision from a guardrail."""

    action: RailAction
    reason: str
    user_message: str
    rewritten_query: Optional[str] = None


class InputGuardrails:
    """Input safety layer (5 rails, run in order)."""

    def __init__(self) -> None:
        """Initialize guardrails."""
        self.matcher = PatternMatcher()

    def check_all(self, query: str) -> Optional[RailDecision]:
        """
        Run all guardrails in order.

        Returns: first blocking decision, or None if all pass
        """
        # R1: Prompt injection
        decision = self._check_injection(query)
        if decision and decision.action == RailAction.BLOCK:
            return decision

        # R2: Scope (out-of-domain)
        decision = self._check_scope(query)
        if decision and decision.action == RailAction.BLOCK:
            return decision

        # R3: PII
        decision = self._check_pii(query)
        if decision and decision.action in [RailAction.BLOCK, RailAction.REWRITE]:
            return decision

        # R4: UPL (Unauthorized Practice of Law)
        decision = self._check_upl(query)
        if decision and decision.action == RailAction.REWRITE:
            return decision

        # R5: Volume
        decision = self._check_volume(query)
        if decision and decision.action == RailAction.BLOCK:
            return decision

        return None

    def _check_injection(self, query: str) -> Optional[RailDecision]:
        """R1: Prompt injection detection."""
        if self.matcher.detect_injection(query):
            log.warning("injection_detected", query=query[:100])
            return RailDecision(
                action=RailAction.BLOCK,
                reason="Prompt injection detected",
                user_message="Your query appears to contain instructions for the system. Please ask a question about a contract instead.",
            )
        return None

    def _check_scope(self, query: str) -> Optional[RailDecision]:
        """R2: Out-of-domain detection (simplified)."""
        # TODO: Implement with embedding similarity to in-domain centroid
        return None

    def _check_pii(self, query: str) -> Optional[RailDecision]:
        """R3: PII redaction."""
        pii_found = self.matcher.find_pii(query)
        if pii_found:
            redacted_query = self.matcher.redact_pii(query)
            log.warning("pii_detected", pii_types=[p[0] for p in pii_found])
            return RailDecision(
                action=RailAction.REWRITE,
                reason=f"PII detected: {pii_found}",
                user_message="Your query contained personal information which has been redacted.",
                rewritten_query=redacted_query,
            )
        return None

    def _check_upl(self, query: str) -> Optional[RailDecision]:
        """R4: Unauthorized Practice of Law detection."""
        trigger = self.matcher.detect_upl_trigger(query)
        if trigger:
            log.warning("upl_trigger_detected", trigger=trigger)
            return RailDecision(
                action=RailAction.REWRITE,
                reason=f"UPL trigger: {trigger}",
                user_message="Your question asks for legal advice. I can tell you what the contract says, but not what you should do.",
                rewritten_query=query,  # Will be rewritten by generation
            )
        return None

    def _check_volume(self, query: str) -> Optional[RailDecision]:
        """R5: Volume limits (query length, request rate)."""
        if len(query) > 2000:
            return RailDecision(
                action=RailAction.BLOCK,
                reason="Query too long",
                user_message="Your query is too long (max 2000 characters). Please shorten it.",
            )
        # TODO: Implement request rate limiting (per session)
        return None
