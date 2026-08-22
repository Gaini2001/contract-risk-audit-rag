"""Simple chunking with pure Python (no external dependencies)."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Chunk:
    """A document chunk (child or parent)."""

    chunk_id: str
    parent_id: Optional[str]
    contract_id: str
    document_name: str
    contract_type: str
    section_path: str
    heading: str
    display_text: str
    embed_text: str
    char_start: int
    char_end: int
    n_tokens: int
    position_pct: float
    referenced_terms: List[str] = field(default_factory=list)
    structure_quality: str = "high"


class ChunkBuilder:
    """Build chunks using simple sliding window (no external deps)."""

    PARENT_CHUNK_SIZE = 4800  # chars ≈ 1200 tokens
    PARENT_OVERLAP = 800      # chars
    CHILD_CHUNK_SIZE = 800    # chars ≈ 200 tokens
    CHILD_OVERLAP = 200       # chars

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Rough token count: word count / 0.75."""
        words = len(text.split())
        return max(1, int(words / 0.75))

    def _split_text(self, text: str, chunk_size: int, overlap: int) -> List[tuple]:
        """Split text using sliding window on paragraphs, returning (text, char_start, char_end)."""
        chunks = []
        pos = 0

        while pos < len(text):
            # Extract chunk
            chunk_end = min(pos + chunk_size, len(text))
            raw_chunk = text[pos:chunk_end]

            # Try to break at paragraph boundary
            if chunk_end < len(text):
                last_para = raw_chunk.rfind("\n\n")
                if last_para > chunk_size // 2:
                    chunk_end = pos + last_para
                    raw_chunk = text[pos:chunk_end]

            stripped = raw_chunk.strip()
            if len(stripped) > 50:
                l_stripped = len(raw_chunk) - len(raw_chunk.lstrip())
                c_start = pos + l_stripped
                c_end = c_start + len(stripped)
                chunks.append((stripped, c_start, c_end))

            next_pos = chunk_end - overlap
            if next_pos <= pos:
                pos = pos + max(1, chunk_size // 2)
            else:
                pos = next_pos

        return chunks

    def build_parent_chunks(
        self,
        contract_id: str,
        document_name: str,
        contract_type: str,
        cleaned_text: str,
    ) -> List[Chunk]:
        """Build parent chunks from contract text."""
        parent_splits = self._split_text(
            cleaned_text, self.PARENT_CHUNK_SIZE, self.PARENT_OVERLAP
        )
        parents = []

        for idx, (text, start_offset, end_offset) in enumerate(parent_splits):
            parent = Chunk(
                chunk_id=f"{contract_id}__p{idx:04d}",
                parent_id=None,
                contract_id=contract_id,
                document_name=document_name,
                contract_type=contract_type,
                section_path=str(idx),
                heading=f"Section {idx}",
                display_text=text,
                embed_text=text,
                char_start=start_offset,
                char_end=end_offset,
                n_tokens=self.estimate_tokens(text),
                position_pct=(idx / max(1, len(parent_splits))) * 100,
                structure_quality="high",
            )
            parents.append(parent)

        return parents

    def build_child_chunks(
        self, parent_text: str, parent_id: str, contract_id: str, document_name: str, parent_char_start: int = 0
    ) -> List[Chunk]:
        """Build child chunks from parent text."""
        child_splits = self._split_text(
            parent_text, self.CHILD_CHUNK_SIZE, self.CHILD_OVERLAP
        )
        children = []

        for idx, (text, start_offset, end_offset) in enumerate(child_splits):
            child = Chunk(
                chunk_id=f"{parent_id}__c{idx:04d}",
                parent_id=parent_id,
                contract_id=contract_id,
                document_name=document_name,
                contract_type="",
                section_path="",
                heading="",
                display_text=text,
                embed_text=text,
                char_start=parent_char_start + start_offset,
                char_end=parent_char_start + end_offset,
                n_tokens=self.estimate_tokens(text),
                position_pct=(idx / max(1, len(child_splits))) * 100,
            )
            children.append(child)

        return children
