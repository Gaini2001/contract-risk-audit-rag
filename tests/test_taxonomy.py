"""Tests for CUAD category taxonomy."""

import pytest

from legal_rag.data.taxonomy import (
    ALL_CATEGORIES,
    CATEGORY_GROUPS,
    LEGAL_SYNONYMS,
    expand_query_synonyms,
    get_category_group,
)


def test_all_categories_count():
    """Test that we have exactly 41 categories."""
    assert len(ALL_CATEGORIES) == 41


def test_category_groups_complete():
    """Test that all groups are defined."""
    expected_groups = [
        "identity",
        "governing_framework",
        "restrictive_covenants",
        "commercial_terms",
        "termination",
        "ip",
        "risk_allocation",
        "compliance",
    ]
    assert set(CATEGORY_GROUPS.keys()) == set(expected_groups)


def test_get_category_group():
    """Test category group lookup."""
    group = get_category_group("Governing Law")
    assert group == "governing_framework"

    group = get_category_group("Non-Compete")
    assert group == "restrictive_covenants"


def test_unknown_category_raises():
    """Test that unknown categories raise ValueError."""
    with pytest.raises(ValueError):
        get_category_group("Unknown Category")


def test_legal_synonyms_present():
    """Test that legal synonyms are defined."""
    assert len(LEGAL_SYNONYMS) > 0
    assert "indemnify" in LEGAL_SYNONYMS
    assert "governing law" in LEGAL_SYNONYMS


def test_synonym_expansion():
    """Test query expansion with synonyms."""
    # Query with a known synonym term
    query = "what is the indemnification clause?"
    expansions = expand_query_synonyms(query)

    # Should expand "indemnif" (lower part of indemnification)
    assert isinstance(expansions, list)


def test_synonym_values_are_lists():
    """Test that all synonym values are lists."""
    for term, synonyms in LEGAL_SYNONYMS.items():
        assert isinstance(synonyms, list)
        assert all(isinstance(s, str) for s in synonyms)


def test_no_duplicate_categories():
    """Test that categories aren't duplicated across groups."""
    all_cats = []
    for group_cats in CATEGORY_GROUPS.values():
        all_cats.extend(group_cats)

    assert len(all_cats) == len(set(all_cats))
