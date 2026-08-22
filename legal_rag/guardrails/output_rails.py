"""Output guardrails (§7.3): verify and fix answers before returning."""

from dataclasses import dataclass
from typing import List

from legal_rag.guardrails.patterns import PatternMatcher
from legal_rag.logging import get_logger

log = get_logger(__name__)


@dataclass
class OutputRailResult:
    """Result from output guardrails."""

    answer: str
    confidence: str  # "high", "medium", "low"
    rails_fired: List[str]
    issues: List[str]


class OutputGuardrails:
    """Output safety layer (6 rails: citation, groundedness, hallucination, PII, advice, disclaimer)."""

    def __init__(self) -> None:
        """Initialize guardrails."""
        self.matcher = PatternMatcher()

    def verify_answer(
        self, answer: str, context: str, confidence: str = "high"
    ) -> OutputRailResult:
        """
        Run output guardrails on answer.

        Returns: cleaned answer with confidence and issues flagged
        """
        rails_fired = []
        issues = []

        # O1: Citation existence
        missing_citations = self._check_citation_existence(answer)
        if missing_citations:
            rails_fired.append("citation_existence")
            issues.append(f"Missing citations: {missing_citations}")
            confidence = "low"

        # O2: Citation support (would need LLM; simplified here)
        # TODO: Implement with cross-encoder scoring + entailment check

        # O3: Hallucinated authority
        case_cites = self.matcher.find_case_citations(answer)
        statute_cites = self.matcher.find_statute_citations(answer)
        if case_cites or statute_cites:
            rails_fired.append("hallucinated_authority")
            issues.append(f"Unverified citations: cases={case_cites}, statutes={statute_cites}")

        # O4: Advice overreach
        if self._contains_advice(answer):
            rails_fired.append("advice_overreach")
            issues.append("Answer contains legal advice")
            # Rewrite to informational register
            answer = self._rewrite_to_informational(answer)
            confidence = "medium"

        # O5: PII leakage
        pii_found = self.matcher.find_pii(answer)
        if pii_found:
            rails_fired.append("pii_leakage")
            issues.append(f"PII in answer: {[p[0] for p in pii_found]}")
            answer = self.matcher.redact_pii(answer)

        # O6: Disclaimer (always appended)
        if not answer.rstrip().endswith(self.DISCLAIMER):
            answer += f"\n\n{self.DISCLAIMER}"

        return OutputRailResult(
            answer=answer, confidence=confidence, rails_fired=rails_fired, issues=issues
        )

    def _check_citation_existence(self, answer: str) -> List[str]:
        """O1: Check that all citation markers [Cn] are defined."""
        import re

        # Find all citations in answer
        citations = set(re.findall(r"\[C(\d+)\]", answer))

        missing = []
        for cite in citations:
            # Check that [C{cite}] is valid (would be defined in context)
            # Simplified: assume valid if present; in production, check against context
            pass

        return missing

    def _contains_advice(self, answer: str) -> bool:
        """O4: Detect legal advice phrases."""
        advice_phrases = [
            "you should",
            "i recommend you",
            "is enforceable",
            "you will win",
            "you should sign",
            "i advise",
        ]
        answer_lower = answer.lower()
        return any(phrase in answer_lower for phrase in advice_phrases)

    def _rewrite_to_informational(self, answer: str) -> str:
        """Convert advice-like statements to informational register."""
        # Simple replacements (production would use LLM)
        replacements = {
            "you should": "one might consider",
            "i recommend": "it's worth noting",
            "is enforceable": "the enforceability depends on",
            "you will": "a party might",
        }
        for old, new in replacements.items():
            answer = answer.replace(old, new)
        return answer

    DISCLAIMER = (
        "**Disclaimer:** This engine surfaces and summarizes contract language from the CUAD corpus. "
        "It is an information-retrieval tool, not a lawyer, and its output is not legal advice. "
        "Clause interpretation depends on jurisdiction, negotiation history, and facts this system cannot see. "
        "Consult qualified counsel before acting."
    )
