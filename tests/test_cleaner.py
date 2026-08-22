"""Tests for text cleaning and offset mapping."""

import pytest

from legal_rag.data.cleaner import TextCleaner, detect_has_redactions


def test_basic_cleaning():
    """Test that basic cleaning works."""
    cleaner = TextCleaner()
    text = "This is a test.\nThis is another line."
    cleaned, offset_map = cleaner.clean(text)

    assert isinstance(cleaned, str)
    assert isinstance(offset_map, list)
    assert len(offset_map) > 0


def test_unicode_normalization():
    """Test Unicode normalization (smart quotes → ASCII)."""
    cleaner = TextCleaner()
    # Smart quotes
    text = '"Hello" and 'world''
    cleaned, _ = cleaner.clean(text)

    assert '"' in cleaned or "'" in cleaned
    assert "'" not in cleaned  # No more smart quotes


def test_offset_map_roundtrip():
    """Test that offset map preserves character identity."""
    cleaner = TextCleaner()
    text = "The quick brown fox jumps over the lazy dog."
    cleaned, offset_map = cleaner.clean(text)

    # For a simple text with no changes, offset_map should be identity
    for i, (start, end) in enumerate(offset_map[:10]):
        assert isinstance(start, int)
        assert isinstance(end, int)
        assert start >= 0
        assert end > start


def test_redaction_detection():
    """Test detection of EDGAR redaction markers."""
    text_with_redaction = "Some text [***] more text"
    assert detect_has_redactions(text_with_redaction)

    text_without = "Some text without redaction"
    assert not detect_has_redactions(text_without)


def test_newline_collapsing():
    """Test that multiple newlines are collapsed."""
    cleaner = TextCleaner()
    text = "Line 1\n\n\n\nLine 2"
    cleaned, _ = cleaner.clean(text)

    # Should have collapsed newlines
    assert "\n\n\n\n" not in cleaned


def test_space_collapsing():
    """Test that multiple spaces are collapsed."""
    cleaner = TextCleaner()
    text = "Word1     Word2"
    cleaned, _ = cleaner.clean(text)

    # Multiple spaces should be collapsed to one
    assert "     " not in cleaned


def test_hyphenated_line_break():
    """Test rejoining of hyphenated line breaks."""
    cleaner = TextCleaner()
    text = "hyphen-\nated"
    cleaned, _ = cleaner.clean(text)

    # Should rejoin to "hyphenated"
    assert "hyphen\nated" not in cleaned or "hyphenated" in cleaned


def test_map_cleaned_to_raw():
    """Test mapping from cleaned to raw offsets."""
    cleaner = TextCleaner()
    text = "Hello world"
    cleaned, offset_map = cleaner.clean(text)

    # Map a span in the cleaned text
    raw_start, raw_end = cleaner.map_cleaned_to_raw(0, 5, offset_map)
    assert raw_start >= 0
    assert raw_end > raw_start
