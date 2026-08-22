"""Gold set construction and span-to-chunk alignment (§4.4)."""

import difflib
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class GoldSpan:
    """A ground-truth span from master_clauses."""

    query_id: str
    contract_id: str
    category: str
    gold_spans: List[dict]  # [{"start": int, "end": int, "text": str}, ...]
    gold_chunk_ids: List[str]
    gold_parent_ids: List[str]
    normalized_answer: str
    is_answerable: bool = True


class SpanAligner:
    """Align gold spans from master_clauses to chunk IDs."""

    def __init__(self) -> None:
        """Initialize aligner."""
        self.fuzzy_threshold = 0.92  # difflib SequenceMatcher ratio threshold

    def find_span_in_text(self, span_text: str, raw_text: str) -> Optional[Tuple[int, int]]:
        """
        Find a span in raw text.

        Three-tier approach:
        1. Exact match
        2. Whitespace-normalized match
        3. Fuzzy match (difflib SequenceMatcher ≥ 0.92)

        Returns: (start_offset, end_offset) or None
        """
        # Tier 1: Exact match
        idx = raw_text.find(span_text)
        if idx != -1:
            return idx, idx + len(span_text)

        # Tier 2: Flexible whitespace & case-insensitive regex search
        import re
        normalized_span = " ".join(span_text.split())
        if normalized_span:
            pattern = re.escape(normalized_span).replace(r"\ ", r"\s+")
            match = re.search(pattern, raw_text, re.IGNORECASE)
            if match:
                return match.start(), match.end()

        # Tier 3: Word-anchored fast fuzzy search
        import re
        span_len = len(span_text)
        stopwords = {"shall", "party", "agreement", "section", "notice", "hereof", "thereof", "contract", "company", "parties", "pursuant"}
        words = [w for w in re.findall(r"\b[a-zA-Z]{6,}\b", span_text) if w.lower() not in stopwords]
        words.sort(key=len, reverse=True)

        candidate_indices = set()
        for w in words[:2]:
            pos = 0
            count = 0
            while pos < len(raw_text) and count < 8:
                c_idx = raw_text.find(w, pos)
                if c_idx == -1:
                    break
                candidate_indices.add(max(0, c_idx - span_len // 2))
                candidate_indices.add(c_idx)
                pos = c_idx + len(w)
                count += 1

        if not candidate_indices:
            return None

        best_ratio = 0.0
        best_match = None
        span_len = len(span_text)

        for i in candidate_indices:
            i_end = min(i + span_len, len(raw_text))
            raw_substr = raw_text[i:i_end]
            ratio = difflib.SequenceMatcher(None, span_text, raw_substr).ratio()

            if ratio > best_ratio:
                best_ratio = ratio
                best_match = (i, i_end)

        if best_ratio >= self.fuzzy_threshold:
            return best_match

        return None

    def _find_in_raw_by_normalized(self, span_text: str, raw_text: str) -> Optional[Tuple[int, int]]:
        """Find a whitespace-normalized span in raw text."""
        span_normalized = " ".join(span_text.split())
        raw_normalized = " ".join(raw_text.split())

        idx = raw_normalized.find(span_normalized)
        if idx == -1:
            return None

        # Map back to raw text (approximate)
        raw_idx = 0
        for normalized_idx, char in enumerate(raw_normalized):
            if normalized_idx == idx:
                break
            if char != " ":
                # Count non-space characters in raw
                while raw_idx < len(raw_text) and raw_text[raw_idx] == " ":
                    raw_idx += 1
                raw_idx += 1

        # Find end by counting characters in span
        end_raw_idx = raw_idx
        count = 0
        for char in span_normalized:
            if char != " ":
                while end_raw_idx < len(raw_text) and raw_text[end_raw_idx] == " ":
                    end_raw_idx += 1
                end_raw_idx += 1
                count += 1

        return raw_idx, end_raw_idx

    def find_overlapping_chunks(
        self, gold_start: int, gold_end: int, chunks: List[dict]
    ) -> List[str]:
        """
        Find all child chunks that overlap a gold span.

        Overlap: chunk [c_start, c_end) overlaps gold [gold_start, gold_end)
        if c_start < gold_end and c_end > gold_start
        """
        overlapping = []

        for chunk in chunks:
            c_start = chunk["char_start"]
            c_end = chunk["char_end"]

            # Check for overlap
            if c_start < gold_end and c_end > gold_start:
                overlapping.append(chunk["chunk_id"])

        return overlapping

    def align_gold_spans(
        self,
        extracted_span_text: str,
        normalized_answer: str,
        contract_id: str,
        category: str,
        raw_text: str,
        chunks: List[dict],
    ) -> Optional[GoldSpan]:
        """
        Align a single gold span to chunks.

        Returns: GoldSpan object or None if alignment fails
        """
        # Find span in raw text
        span_offsets = self.find_span_in_text(extracted_span_text, raw_text)

        if span_offsets is None:
            return None

        gold_start, gold_end = span_offsets

        # Find overlapping chunks
        chunk_ids = self.find_overlapping_chunks(gold_start, gold_end, chunks)

        if not chunk_ids:
            return None

        # Extract parent IDs from chunk IDs
        parent_ids = list(set(chunk["parent_id"] for chunk in chunks if chunk["chunk_id"] in chunk_ids))

        query_id = f"{contract_id}__{category.lower().replace(' ', '_')}"

        return GoldSpan(
            query_id=query_id,
            contract_id=contract_id,
            category=category,
            gold_spans=[{"start": gold_start, "end": gold_end, "text": extracted_span_text}],
            gold_chunk_ids=chunk_ids,
            gold_parent_ids=parent_ids,
            normalized_answer=normalized_answer,
            is_answerable=True,
        )
