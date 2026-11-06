"""Splitter behaviour, anchored on real patterns from the 5-contract survey."""

from clausesight.ingestion.clean import SourceLine
from clausesight.ingestion.split import (
    ShapeRegistry,
    _depth_of,
    extract_defined_term,
    extract_heading,
    is_clause_start,
    parse_label,
    slug_label,
)


def line(text, *, bold=0.0, page=1, indent=50.0):
    return SourceLine(text=text, page=page, char_start=0, char_end=len(text),
                      bold_fraction=bold, indent=indent, word_count=len(text.split()))


# --- label parsing -------------------------------------------------------------------------

def test_glued_numbers_parse():
    """MediWound glues the number to the text. A pattern requiring trailing whitespace found
    ZERO two-level numbers in a document that has dozens -- the survey's key finding."""
    for text, expected in [('1.1"Affiliate" means any firm', "1.1"),
                           ("1.Definitions", "1"),
                           ("5.6Sampling and Testing Procedures", "5.6")]:
        got = parse_label(text)
        assert got is not None and got.raw == expected, text


def test_dotted_depth_is_self_describing():
    assert parse_label("5.6.1 The sampling procedures").dotted_depth == 3
    assert parse_label("1. Definitions").dotted_depth == 1


def test_bracketed_forms_have_no_intrinsic_depth():
    assert parse_label("(a) License Grant.").dotted_depth is None
    assert parse_label("(iv) use the Titles").shape == "paren_roman_lower"


# --- THE CENTRAL DECISION -----------------------------------------------------------------

def test_same_token_gets_different_depth_in_different_documents():
    """'(a)' is depth 2 in Ideanomics (1. -> (a)) but depth 4 in Soupman
    (1. -> 1.1 -> 1.1.1 -> (a)). A global shape->depth table would be wrong for one of them,
    and wrong silently."""
    label = parse_label("(a) something")

    ideanomics = ShapeRegistry()
    assert _depth_of(label, 1, ideanomics) == 2      # enclosed by '1.'

    soupman = ShapeRegistry()
    assert _depth_of(label, 3, soupman) == 4         # enclosed by '1.1.1'


def test_learned_depth_is_sticky_within_a_document():
    """Once learned, the reading is fixed, so later occurrences land consistently even where
    the enclosing context differs."""
    reg = ShapeRegistry()
    label = parse_label("(a) first occurrence")
    assert _depth_of(label, 1, reg) == 2
    assert _depth_of(parse_label("(b) deeper context"), 3, reg) == 2


def test_part_reset_forgets_learned_depths():
    """Exhibit numbering is independent: Oasys Exhibit A restarts at '1.0'."""
    reg = ShapeRegistry()
    _depth_of(parse_label("(a) x"), 3, reg)
    reg.reset()
    assert _depth_of(parse_label("(a) x"), 1, reg) == 2


def test_dotted_depth_cannot_skip_a_level():
    """Oasys Exhibit A opens at '1.0' with no '1.' above it. Unclamped, the clause would claim
    a parent that does not exist."""
    reg = ShapeRegistry()
    assert _depth_of(parse_label("1.0 ORDER FORM EFFECTIVE DATE"), 0, reg) == 1


# --- clause-start detection ---------------------------------------------------------------

def test_wrapped_cross_reference_is_not_a_clause_start():
    """Soupman: '...contrary to the terms of' / 'Section 12 of this Agreement.'"""
    prev = line("without our prior written consent, contrary to the terms of")
    cur = line("Section 12 of this Agreement.")
    assert not is_clause_start(cur, prev, parse_label(cur.text))


def test_comma_after_label_is_continuation():
    """Oasys: '...contained in Section' / '4.1, HSNS's sole and exclusive remedy'."""
    prev = line("For any breach of the warranties contained in Section")
    cur = line("4.1, HSNS's sole and exclusive remedy shall be:")
    assert not is_clause_start(cur, prev, parse_label(cur.text))


def test_bold_line_is_a_clause_start():
    cur = line("1.2 Non-Exclusive Grant", bold=1.0)
    assert is_clause_start(cur, line("...prior sentence ended."), parse_label(cur.text))


def test_caps_runin_is_a_clause_start_without_bold():
    """Oasys is entirely Courier with zero bold; ALL-CAPS-then-period is the only signal."""
    cur = line("1.1 OUTSOURCING LICENSE. Subject to the terms of this Agreement")
    assert is_clause_start(cur, line("Previous sentence ended."), parse_label(cur.text))


def test_quote_after_label_is_a_clause_start():
    cur = line('1.1"Affiliate" means any firm, person or company')
    assert is_clause_start(cur, line("shall have the same meaning throughout."), parse_label(cur.text))


# --- labels for unnumbered clauses ---------------------------------------------------------

def test_defined_term_extraction_handles_curly_quotes():
    assert extract_defined_term('“Barrel” means forty-two (42) U.S. gallons') == "Barrel"
    assert extract_defined_term('"Affiliate" means any firm') == "Affiliate"
    assert extract_defined_term("2.1 This Agreement is effective") is None


def test_slug_rejects_id_delimiters():
    """'|', '/' and '#' delimit make_clause_id; a term containing one would corrupt ids."""
    for ch in "|/#":
        assert ch not in slug_label(f"Order{ch}Invoice")


def test_slug_preserves_case():
    assert slug_label("Change in Law Event") == "Change-in-Law-Event"


# --- headings ------------------------------------------------------------------------------

def test_heading_flavours():
    standalone = line("1.2 Non-Exclusive Grant", bold=1.0)
    assert extract_heading(standalone, parse_label(standalone.text)) == "Non-Exclusive Grant"

    runin = line("1.1 OUTSOURCING LICENSE. Subject to the terms of this Agreement and Scope")
    assert extract_heading(runin, parse_label(runin.text)) == "OUTSOURCING LICENSE"

    none_ = line("2.1 This Agreement is effective June 11, 2015 and shall continue thereafter")
    assert extract_heading(none_, parse_label(none_.text)) is None
