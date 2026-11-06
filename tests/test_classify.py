"""Classifier behaviour. Headings here are real, taken from the 5 sample contracts."""

from clausesight.ingestion.classify import classify_clauses, classify_heading
from clausesight.models.clause import Clause, ClauseType, DocPart


def _c(cid, path, heading=None, parent=None):
    return Clause(
        id=cid, document_id="d", part=DocPart.BODY, section_path=path, ordinal=0,
        heading=heading, parent_id=parent, text="t",
        page_start=1, page_end=1, char_start=0, char_end=5,
    )


def test_real_headings_from_the_corpus_classify():
    cases = {
        "Liability and Indemnity": ClauseType.INDEMNIFICATION,       # MediWound 7
        "Confidentiality": ClauseType.CONFIDENTIALITY,               # MediWound 8
        "Governing Law and Disputes": ClauseType.GOVERNING_LAW,      # MediWound 15
        "Definitions": ClauseType.DEFINITIONS,                       # MPLX 1
        "GRANT OF FRANCHISE": ClauseType.LICENSE_GRANT,              # Soupman 1
        "OUTSOURCING LICENSE": ClauseType.LICENSE_GRANT,             # Oasys 1.1
        "Insurance": ClauseType.INSURANCE,                           # MediWound 7A
        "Audit Rights": ClauseType.AUDIT_RIGHTS,
        "Notices": ClauseType.NOTICES,                               # MediWound 14
    }
    for heading, expected in cases.items():
        assert classify_heading(heading) is expected, heading


def test_narrower_rules_win_over_broader_ones():
    """'Post-Termination Services' must not be swallowed by the 'terminat' rule, and
    'Limitation of Consequential Damages' must not be read as a warranty."""
    assert classify_heading("Post-Termination Services") is ClauseType.POST_TERMINATION_SERVICES
    assert classify_heading("Effects of Termination") is ClauseType.TERMINATION
    assert (classify_heading("Limitation of Consequential Damages")
            is ClauseType.LIMITATION_OF_LIABILITY)


def test_no_rule_firing_is_not_the_same_as_other():
    """OTHER means 'looked and nothing fits'. None means 'no rule fired'. Collapsing them
    would let Layer 5 read a half-processed document as evidence of absence."""
    assert classify_heading("Professional Manner") is None       # real Oasys heading, no type
    assert classify_heading(None) is None


def test_own_heading_beats_inheritance():
    parent = _c("p", ("1",), heading="Confidentiality")
    child = _c("c", ("1", "1.1"), heading="Insurance", parent="p")
    out = {c.id: c for c in classify_clauses([parent, child])}
    assert out["c"].clause_type is ClauseType.INSURANCE
    assert out["c"].type_inherited_from is None


def test_inheritance_records_which_ancestor_supplied_the_type():
    """Soupman 1.3.1 is a fragment under '1.3 Our Reserved Rights'. Inheritance is lossy, so
    the ancestor must be recorded -- a carve-out under an indemnity is not an indemnity."""
    grandparent = _c("g", ("1",), heading="Indemnification")
    parent = _c("p", ("1", "1.3"), parent="g")
    child = _c("c", ("1", "1.3", "1.3.1"), parent="p")
    out = {c.id: c for c in classify_clauses([grandparent, parent, child])}
    assert out["c"].clause_type is ClauseType.INDEMNIFICATION
    assert out["c"].type_inherited_from == "g"          # nearest classifying ancestor
    assert out["c"].type_source == "rule"


def test_inheritance_can_be_switched_off():
    parent = _c("p", ("1",), heading="Indemnification")
    child = _c("c", ("1", "1.1"), parent="p")
    out = {c.id: c for c in classify_clauses([parent, child], inherit=False)}
    assert out["c"].clause_type is ClauseType.UNCLASSIFIED


def test_unclassified_carries_no_fabricated_provenance():
    out = classify_clauses([_c("x", ("1",))])[0]
    assert out.clause_type is ClauseType.UNCLASSIFIED
    assert out.type_source is None and out.classifier_version is None


def test_rule_assigned_types_never_carry_confidence():
    """A regex has no calibrated confidence; inventing one would be a fabricated metric."""
    out = classify_clauses([_c("x", ("1",), heading="Insurance")])[0]
    assert out.type_confidence is None
    assert out.classifier_version is not None


def test_classification_does_not_mutate_input():
    original = _c("x", ("1",), heading="Insurance")
    classify_clauses([original])
    assert original.clause_type is ClauseType.UNCLASSIFIED
