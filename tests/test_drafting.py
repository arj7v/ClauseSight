"""Clause editor: assembly rules, suggestions and PDF output."""

import io

import pdfplumber

from clausesight.drafting.library import BY_KEY, suggest
from clausesight.drafting.render import (
    Added,
    Edits,
    assemble,
    flat,
    front_matter,
    next_section_number,
    render_pdf,
    strip_signature,
)
from clausesight.models.clause import Clause, ClauseType, DocPart, make_clause_id

DOC = "doc"


def clause(path, text, parent=None, ctype=ClauseType.UNCLASSIFIED, ordinal=0, heading=None):
    return Clause(
        id=make_clause_id(DOC, DocPart.BODY, None, path), document_id=DOC, part=DocPart.BODY,
        number=path[-1], section_path=path, parent_id=parent, ordinal=ordinal, heading=heading,
        text=text, page_start=1, page_end=1, char_start=ordinal * 100, char_end=ordinal * 100 + 50,
        clause_type=ctype, type_source="rule" if ctype is not ClauseType.UNCLASSIFIED else None)


def sample():
    c1 = clause(("1",), "1. DEFINITIONS. Terms have these meanings.", ordinal=0, heading="DEFINITIONS",
                ctype=ClauseType.DEFINITIONS)
    c1a = clause(("1", "a"), "(a) “Affiliate” means a controlled entity.", parent=c1.id, ordinal=1)
    c2 = clause(("2",), "2. PAYMENT. Fees are due in thirty days.", ordinal=2, heading="PAYMENT",
                ctype=ClauseType.PAYMENT)
    c12 = clause(("12",), "12. GENERAL. This is the last clause. ACME CORP. By: ____ Name:", ordinal=3,
                 heading="GENERAL")
    return [c1, c1a, c2, c12]


def test_removing_a_clause_removes_its_subclauses():
    cl = sample()
    body, _ = assemble(cl, Edits(removed={cl[0].id}))
    ids = [b.clause_id for b in body]
    assert cl[0].id not in ids and cl[1].id not in ids and cl[2].id in ids


def test_existing_numbers_are_kept_and_added_clauses_follow_the_last_section():
    cl = sample()
    assert next_section_number(cl) == 13                 # after "12", not after the 3 top-level sections
    body, _ = assemble(cl, Edits(removed={cl[2].id}, added=[Added("Governing Law", "Laws of X.")]))
    assert body[-1].text.startswith("13. GOVERNING LAW.") and body[-1].kind == "added"
    assert any(b.text.startswith("12. GENERAL.") for b in body)   # no renumbering after removal


def test_the_contracts_own_signature_text_is_cut():
    assert strip_signature("Last term. IN WITNESS WHEREOF the parties sign.") == ("Last term.", True)
    assert strip_signature("Notice. ACME CORP. By: ____")[0] == "Notice."
    assert strip_signature("No signature here.") == ("No signature here.", False)
    body, _ = assemble(sample(), Edits())
    assert body[-1].text == "12. GENERAL. This is the last clause."


def test_user_edits_replace_text_verbatim():
    cl = sample()
    body, _ = assemble(cl, Edits(text={cl[2].id: "2. PAYMENT. Fees are due in sixty days."}))
    assert "sixty days" in next(b.text for b in body if b.clause_id == cl[2].id)


def test_greek_question_mark_is_mapped_to_a_semicolon():
    assert flat("list; provided") == "list; provided"


def test_suggestions_are_deterministic_and_carry_their_evidence():
    cl = sample()
    flags = [{"flag": "MISSING_LIABILITY_CAP", "basis": "Cap On Liability"}]
    s1, s2 = suggest(cl, flags), suggest(cl, flags)
    assert [x.template.key for x in s1] == [x.template.key for x in s2]
    assert s1[0].template.key == "limitation_of_liability" and s1[0].evidence == "risk flag"
    keys = {x.template.key for x in s1}
    assert "governing_law" in keys                       # no clause typed governing_law
    assert all(x.evidence == "type not found" for x in s1[1:])
    assert all(x.template.clause_type is not ClauseType.PAYMENT for x in s1)   # payment exists


def test_front_matter_defaults_come_from_the_text_before_the_first_clause():
    text = ("Exhibit 10.1\nMASTER SERVICES AGREEMENT\nThis Agreement is made between ACME, INC., "
            "a Delaware corporation, and BETA LLC (“Beta”).\n")
    first = clause(("1",), "1. X.", ordinal=1)
    first = first.model_copy(update={"char_start": len(text), "char_end": len(text) + 5})
    title, pre, a, b = front_matter(text + "1. X.", [first])
    assert title == "MASTER SERVICES AGREEMENT"
    assert (a, b) == ("ACME, INC.", "BETA LLC")
    assert "Exhibit 10.1" not in pre


def test_pdf_contains_the_edited_contract():
    cl = sample()
    t = BY_KEY["governing_law"]
    body, ex = assemble(cl, Edits(removed={cl[2].id}, added=[Added(t.heading, t.text, t.key)]))
    pdf = render_pdf("Test Agreement", "Preamble text.", "Acme Corp.", "Beta LLC", body, ex)
    assert pdf[:5] == b"%PDF-"
    with pdfplumber.open(io.BytesIO(pdf)) as d:
        text = "\n".join(p.extract_text() or "" for p in d.pages)
    assert "TEST AGREEMENT" in text and "13. GOVERNING LAW." in text and "IN WITNESS WHEREOF" in text
    assert "Fees are due" not in text                     # removed clause is gone
    assert f"Page 1 of {len(d.pages)}" in text
