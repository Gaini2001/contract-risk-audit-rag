"""Tests for contract chunking."""

import pytest

from legal_rag.data.chunker import ChunkBuilder, ContractStructureParser


def test_structure_detection():
    """Test section boundary detection."""
    parser = ContractStructureParser()

    text = """
    ARTICLE I - Definitions
    This is the definitions section.

    ARTICLE II - Term
    This is the term section.

    SECTION 2.1 - Renewal
    Details here.
    """

    sections, quality = parser.detect_structure(text)
    assert quality in ["high", "low"]
    assert isinstance(sections, list)


def test_chunk_builder_initialization():
    """Test that ChunkBuilder initializes correctly."""
    builder = ChunkBuilder()
    assert builder.CHILD_TARGET_TOKENS == 200
    assert builder.PARENT_MAX_TOKENS == 1400


def test_token_estimation():
    """Test token count estimation."""
    builder = ChunkBuilder()

    text = "The quick brown fox jumps over the lazy dog."
    tokens = builder.estimate_tokens(text)

    assert tokens > 0
    assert isinstance(tokens, int)


def test_sentence_splitting():
    """Test sentence tokenization."""
    builder = ChunkBuilder()

    text = "This is the first sentence. This is the second sentence. Here is the third."
    sentences = builder.split_into_sentences(text)

    assert len(sentences) >= 2
    assert all(isinstance(s, str) for s in sentences)


def test_child_chunk_building():
    """Test child chunk creation."""
    builder = ChunkBuilder()

    parent_text = """
    This is a long contract section that needs to be chunked.
    It contains multiple sentences that should be grouped together.
    The chunking process uses a sliding window approach.
    Child chunks overlap to maintain context across boundaries.
    """

    children = builder.build_child_chunks(parent_text, "test_parent", "test_contract", "Test Document")

    assert len(children) > 0
    assert all(hasattr(child, "chunk_id") for child in children)
    assert all(hasattr(child, "display_text") for child in children)
    # All children should have tokens <= max
    assert all(child.n_tokens <= builder.CHILD_MAX_TOKENS for child in children)


def test_parent_chunk_building():
    """Test parent chunk creation."""
    builder = ChunkBuilder()

    text = "\n\n".join(["This is paragraph {}.".format(i) for i in range(50)])

    parents = builder.build_parent_chunks(text, "test_contract", "Test Document", "Test Type")

    assert len(parents) > 0
    assert all(isinstance(p, tuple) and len(p) == 2 for p in parents)
    # All parents should have reasonable token counts
    for parent_id, parent_text in parents:
        tokens = builder.estimate_tokens(parent_text)
        assert tokens <= builder.PARENT_MAX_TOKENS


def test_no_leakage():
    """Test that chunks don't contain gold labels in metadata."""
    builder = ChunkBuilder()

    parent_text = "Sample contract text for chunking."
    children = builder.build_child_chunks(parent_text, "parent_1", "contract_1", "Sample Doc")

    for child in children:
        # Check that sensitive fields don't exist
        assert not hasattr(child, "gold_label")
        assert not hasattr(child, "category_true")
        assert not hasattr(child, "answer")
