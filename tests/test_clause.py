"""Invariants of the data model. These guard decisions, not implementation details."""

import pytest
from pydantic import ValidationError

from clausesight.models.clause import (
    Clause,
    ClauseType,
    DocPart,
    NormalizedTerms,
    make_clause_id,
)


def _clause(**over):
    base = {
        "id": "x", "document_id": "d", "part": DocPart.BODY,
        "section_path": ("4", "4.1"), "ordinal": 0, "text": "t",
        "page_start": 1, "page_end": 1, "char_start": 0, "char_end": 10,
    }
    return Clause(**(base | over))


def test_printed_number_alone_is_not_unique_across_parts():
    """Oasys has '4.1 BY E.PIPHANY' in the body AND a 'Section 4.1' inside Exhibit A.
    If these collided, a citation would point at the wrong clause."""
    body = make_clause_id("oasys", DocPart.BODY, None, ("4", "4.1"))
    exhibit = make_clause_id("oasys", DocPart.EXHIBIT, "Exhibit A", ("4", "4.1"))
    assert body != exhibit
    assert body == "oasys|body|4/4.1"


def test_ids_are_stable_for_identical_structure():
    """The whole point of deriving ids: re-ingesting the same document must reproduce them,
    or every Layer 6 gold label silently rots."""
    args = ("mplx", DocPart.BODY, None, ("1", "Barrel"))
    assert make_clause_id(*args) == make_clause_id(*args)


def test_dup_index_only_affects_repeats():
    first = make_clause_id("d", DocPart.BODY, None, ("1",), 0)
    second = make_clause_id("d", DocPart.BODY, None, ("1",), 1)
    assert first != second and "#" not in first


def test_offsets_must_be_ordered():
    with pytest.raises(ValidationError):
        _clause(char_start=100, char_end=50)


def test_pages_must_be_ordered():
    with pytest.raises(ValidationError):
        _clause(page_start=5, page_end=2)


def test_classified_clause_must_record_its_source():
    """A type with no provenance is unusable: you cannot later distrust a batch of labels
    without knowing which component produced them."""
    with pytest.raises(ValidationError):
        _clause(clause_type=ClauseType.WARRANTY, type_source=None)


def test_confidence_rejected_for_rule_assigned_types():
    """A regex has no calibrated confidence. Inventing one would be a fabricated metric."""
    with pytest.raises(ValidationError):
        _clause(clause_type=ClauseType.WARRANTY, type_source="rule", type_confidence=0.9)


def test_confidence_allowed_for_llm():
    c = _clause(clause_type=ClauseType.WARRANTY, type_source="llm", type_confidence=0.8)
    assert c.type_confidence == 0.8


def test_clause_is_immutable():
    with pytest.raises(ValidationError):
        _clause().text = "changed"


def test_unclassified_is_not_other():
    """Layer 5 absence checks depend on this: 'nothing fits' and 'not yet classified' must
    never collapse, or a half-processed document reports a missing liability cap."""
    assert ClauseType.OTHER is not ClauseType.UNCLASSIFIED


def test_normalized_terms_default_to_unknown_not_zero():
    """None means not found. Zero would be a different legal fact."""
    t = NormalizedTerms()
    assert t.liability_cap_amount is None
    assert t.liability_uncapped is None


def test_money_is_exact():
    from decimal import Decimal
    t = NormalizedTerms(liability_cap_amount="1000000.01")
    assert t.liability_cap_amount == Decimal("1000000.01")


def test_path_str_is_the_citation_label():
    assert _clause(section_path=("5", "5.6", "5.6.1")).path_str == "5 > 5.6 > 5.6.1"


def test_document_id_unique_for_long_shared_prefix():
    """Regression: CUAD filenames sharing their first 80 chars collided (199 PDFs -> 190 ids)."""
    from pathlib import Path

    from clausesight.ingestion.clean import _document_id

    base = "PcquoteComInc_19990721_S-1A_EX-10.11_6377149_EX-10.11_Co-Branding Agreement_long_suffix"
    a, b = _document_id(Path(base + ".pdf")), _document_id(Path(base + "2.pdf"))
    assert a != b
    assert a == _document_id(Path(base + ".pdf"))  # deterministic
