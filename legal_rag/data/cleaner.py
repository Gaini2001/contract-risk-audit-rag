"""Text normalization and cleaning with offset mapping (§4.1)."""

import re
import unicodedata
from typing import List, Tuple

CharOffsetMap = List[Tuple[int, int]]


class TextCleaner:
    """Clean contract text while maintaining offset mapping."""

    def __init__(self) -> None:
        """Initialize cleaner."""
        self.offset_map: CharOffsetMap = []

    def clean(self, text: str) -> Tuple[str, CharOffsetMap]:
        """
        Clean text and return (cleaned_text, offset_map).

        The offset_map maps cleaned offsets back to raw offsets.
        offset_map[i] = (raw_start, raw_end) for cleaned position i.
        """
        cleaned = text

        # R1: Normalize Unicode to NFKC
        cleaned = unicodedata.normalize("NFKC", cleaned)

        # R2: Replace smart quotes/dashes with ASCII
        cleaned = cleaned.replace("‘", "'").replace("’", "'")  # ' '
        cleaned = cleaned.replace("“", '"').replace("”", '"')  # " "
        cleaned = cleaned.replace("–", "-").replace("—", "-")  # – —

        # R3: Collapse multiple newlines (keep 2), but not inside tables
        # Heuristic: if a block has |, assume it's a table
        lines = cleaned.split("\n")
        result_lines = []
        newline_count = 0

        for line in lines:
            if line.strip() == "":
                newline_count += 1
                if newline_count <= 2:
                    result_lines.append("")
            else:
                # Collapse runs of spaces to 1 (unless in a table)
                if "|" not in line:
                    line = re.sub(r" +", " ", line)
                result_lines.append(line)
                newline_count = 0

        cleaned = "\n".join(result_lines)

        # R4: Remove page artifacts (page numbers)
        cleaned = re.sub(r"^\s*(Page\s+)?\d+\s*(of\s+\d+)?\s*$", "", cleaned, flags=re.MULTILINE)

        # R5: Rejoin hyphenated line breaks
        cleaned = re.sub(r"(\w)-\n(\w)", r"\1\2", cleaned)

        # R6: Strip EDGAR boilerplate markers (keep [***] redactions but flag them)
        cleaned = re.sub(r"<PAGE>", "", cleaned)

        # Build offset map by comparing character-by-character
        # This is a simplified version; a production version would track each operation
        offset_map = self._build_offset_map(text, cleaned)

        return cleaned, offset_map

    def _build_offset_map(self, raw: str, cleaned: str) -> CharOffsetMap:
        """
        Build mapping from cleaned offsets to raw offsets.

        Simplified: for each character in cleaned, find its position in raw.
        In production, this would track each cleaning operation precisely.
        """
        offset_map: CharOffsetMap = []
        raw_idx = 0

        for cleaned_idx, char in enumerate(cleaned):
            # Find this character in the raw text starting from raw_idx
            while raw_idx < len(raw) and raw[raw_idx] != char:
                raw_idx += 1

            if raw_idx >= len(raw):
                # Character not found; map to the last position
                offset_map.append((len(raw) - 1, len(raw)))
            else:
                offset_map.append((raw_idx, raw_idx + 1))
                raw_idx += 1

        return offset_map

    def map_cleaned_to_raw(
        self, cleaned_start: int, cleaned_end: int, offset_map: CharOffsetMap
    ) -> Tuple[int, int]:
        """Map a cleaned span back to raw text offsets."""
        if not offset_map or cleaned_start >= len(offset_map):
            return 0, 0

        raw_start = offset_map[cleaned_start][0]
        # Find the end of the raw span
        raw_end = offset_map[min(cleaned_end - 1, len(offset_map) - 1)][1]

        return raw_start, raw_end


def detect_has_redactions(text: str) -> bool:
    """Detect if text contains EDGAR redaction markers."""
    return "[***]" in text
