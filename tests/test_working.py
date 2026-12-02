"""The working contract: one source of truth for every view of an edited contract."""

from clausesight.drafting.render import Added, Edits, assemble
from clausesight.drafting.working import working_contract
from clausesight.models.clause import ClauseType
from tests.test_drafting import sample


def test_no_edits_gives_the_original_clauses_in_order():
    cl = sample()
    w = working_contract(cl, Edits())
    assert [x.id for x in w] == [c.id for c in cl]
    assert all(x.provenance == "original" and x.source is c for x, c in zip(w, cl, strict=True))


def test_removing_a_section_drops_its_subclauses():
    cl = sample()
    ids = {x.id for x in working_contract(cl, Edits(removed={cl[0].id}))}
    assert cl[0].id not in ids and cl[1].id not in ids and cl[2].id in ids


def test_edited_clause_keeps_its_location_but_says_it_was_edited():
    cl = sample()
    w = working_contract(cl, Edits(text={cl[2].id: "2. PAYMENT. Fees are due in sixty days."}))
    x = next(x for x in w if x.id == cl[2].id)
    assert x.provenance == "edited" and "sixty days" in x.text
    assert (x.page_start, x.char_start) == (cl[2].page_start, cl[2].char_start)


def test_saving_unchanged_wording_is_not_an_edit():
    cl = sample()
    w = working_contract(cl, Edits(text={cl[2].id: cl[2].text}))
    assert next(x for x in w if x.id == cl[2].id).provenance == "original"


def test_added_clause_has_no_location_and_takes_its_type_from_the_template():
    w = working_contract(sample(), Edits(added=[Added("Insurance", "Each Party shall insure.", "insurance")]))
    x = w[-1]
    assert x.id == "added/insurance" and x.provenance == "added" and x.template == "insurance"
    assert x.clause_type is ClauseType.INSURANCE
    assert (x.page_start, x.page_end, x.char_start, x.char_end) == (None, None, None, None)
    assert x.source is None


def test_custom_clause_is_typed_by_the_heading_rules():
    w = working_contract(sample(), Edits(added=[Added("Governing Law", "Laws of X.", "custom")]))
    assert w[-1].clause_type is ClauseType.GOVERNING_LAW and w[-1].id == "added/custom/governing-law"


def test_added_ids_are_stable_when_an_earlier_addition_is_removed():
    a, b = Added("Insurance", "x", "insurance"), Added("Notices", "y", "notices")
    before = working_contract(sample(), Edits(added=[a, b]))
    after = working_contract(sample(), Edits(added=[b]))
    assert before[-1].id == after[-1].id == "added/notices"
    assert before[-1].section_path == ("14",) and after[-1].section_path == ("13",)   # number is positional


def test_added_numbering_matches_the_pdf_export():
    cl = sample()
    ed = Edits(added=[Added("Insurance", "x", "insurance"), Added("Notices", "y", "notices")])
    numbers = [x.section_path[0] for x in working_contract(cl, ed) if x.provenance == "added"]
    exported = [b.text.split(".")[0] for b in assemble(cl, ed)[0] if b.kind == "added"]
    assert numbers == exported == ["13", "14"]


def test_working_contract_is_pure():
    cl = sample()
    ed = Edits(removed={cl[0].id}, text={cl[2].id: "new"}, added=[Added("Insurance", "x", "insurance")])
    snapshot = (set(ed.removed), dict(ed.text), list(ed.added), [c.text for c in cl])
    working_contract(cl, ed)
    working_contract(cl, ed)
    assert snapshot == (set(ed.removed), dict(ed.text), list(ed.added), [c.text for c in cl])


def test_table_changes_remove_and_restore_original_clauses():
    from clausesight.drafting.working import apply_table_changes
    cl, ed = sample(), Edits()
    ids = [c.id for c in cl]
    apply_table_changes(ed, {"2": {"include": False}}, ids, [])
    assert ed.removed == {cl[2].id}
    apply_table_changes(ed, {"2": {"include": False}}, ids, [])        # cumulative state: idempotent
    assert ed.removed == {cl[2].id}
    apply_table_changes(ed, {"2": {"include": True}}, ids, [])
    assert ed.removed == set()


def test_unticking_an_added_row_deletes_that_addition():
    from clausesight.drafting.working import apply_table_changes
    cl = sample()
    ed = Edits(added=[Added("Insurance", "x", "insurance"), Added("Notices", "y", "notices")])
    w = working_contract(cl, ed)
    added = {x.id: x.added_index for x in w if x.provenance == "added"}
    row_ids = [c.id for c in cl] + list(added)
    apply_table_changes(ed, {str(len(cl)): {"include": False}}, row_ids, added)   # untick Insurance
    assert [a.source for a in ed.added] == ["notices"]


def test_unticking_deletes_the_right_addition_when_placement_reorders_them():
    from clausesight.drafting.working import apply_table_changes
    cl = _tree()
    # edit order: [Notices at end, Insurance under 15]; contract order: Insurance (15.4) before Notices (17)
    ed = Edits(added=[Added("Notices", "y", "notices"), Added("Insurance", "x", "insurance", "under", cl[0].id)])
    w = working_contract(cl, ed)
    added = {x.id: x.added_index for x in w if x.provenance == "added"}
    assert list(added) == ["added/insurance", "added/notices"]          # contract order
    row_ids = [c.id for c in cl] + list(added)
    apply_table_changes(ed, {str(len(cl)): {"include": False}}, row_ids, added)   # untick the 1st added row
    assert [a.source for a in ed.added] == ["notices"]                  # Insurance went, not Notices


# ------------------------------------------------------------------ placement of added clauses
def _tree():
    """Section 15 with dotted children 15.1-15.3, and 15.3 with lettered (a), (b)."""
    from tests.test_drafting import clause
    s15 = clause(("15",), "15. GENERAL.", ordinal=0, heading="GENERAL")
    s151 = clause(("15", "15.1"), "15.1 Notices. Notice text.", parent=s15.id, ordinal=1, heading="Notices")
    s152 = clause(("15", "15.2"), "15.2 Waiver. Waiver text.", parent=s15.id, ordinal=2, heading="Waiver")
    s153 = clause(("15", "15.3"), "15.3 Law. Governed by X.", parent=s15.id, ordinal=3, heading="Law")
    a = clause(("15", "15.3", "a"), "(a) first.", parent=s153.id, ordinal=4)
    b = clause(("15", "15.3", "b"), "(b) second.", parent=s153.id, ordinal=5)
    s16 = clause(("16",), "16. TERM.", ordinal=6, heading="TERM")
    return [s15, s151, s152, s153, a, b, s16]


def test_child_and_insert_labels_follow_drafting_conventions():
    from clausesight.drafting.working import child_label, insert_label
    assert child_label("15", ["15.1", "15.2", "15.3"]) == "15.4"
    assert child_label("15.3", ["a", "b"]) == "c"
    assert child_label("a", ["i", "ii", "iii"]) == "iv"
    assert child_label("16", []) == "16.1"
    assert child_label("b", []) == "i"
    assert insert_label("15.3", ["15.1", "15.3", "15.4"]) == "15.3A"
    assert insert_label("15.3", ["15.3", "15.3A"]) == "15.3B"
    assert insert_label("15.3A", ["15.3A"]) == "15.3B"
    assert insert_label("b", ["a", "b", "c"]) == "ba"


def test_sub_clause_goes_after_the_anchors_last_descendant():
    cl = _tree()
    ed = Edits(added=[Added("Insurance", "Each Party shall insure.", "insurance", "under", cl[0].id)])
    w = working_contract(cl, ed)
    paths = [x.section_path for x in w]
    i = paths.index(("15", "15.4"))
    assert paths[i - 1] == ("15", "15.3", "b") and paths[i + 1] == ("16",)   # after 15.3's subtree, before 16
    x = w[i]
    assert x.text.startswith("15.4 Insurance.") and x.ancestor_headings == ("GENERAL",)
    assert x.provenance == "added" and x.page_start is None


def test_insert_after_a_clause_uses_an_insert_number_and_nothing_is_renumbered():
    cl = _tree()
    ed = Edits(added=[Added("Insurance", "x", "insurance", "after", cl[1].id),     # after 15.1
                      Added("Notices", "y", "notices", "after", cl[1].id)])        # after 15.1 again
    w = working_contract(cl, ed)
    paths = [x.section_path[-1] for x in w]
    assert paths[:6] == ["15", "15.1", "15.1A", "15.1B", "15.2", "15.3"]
    assert {x.section_path for x in w if x.source} == {c.section_path for c in cl}   # originals untouched


def test_sub_clause_under_a_lettered_list_continues_the_letters():
    cl = _tree()
    w = working_contract(cl, Edits(added=[Added("Carve-out", "z", "custom", "under", cl[3].id)]))
    x = next(x for x in w if x.provenance == "added")
    assert x.section_path == ("15", "15.3", "c") and x.text.startswith("(c) Carve-out.")


def test_end_numbering_ignores_anchored_additions():
    cl = _tree()
    ed = Edits(added=[Added("A", "x", "insurance", "under", cl[0].id), Added("B", "y", "notices")])
    assert working_contract(cl, ed)[-1].section_path == ("17",)


def test_removing_the_anchor_hides_the_addition_and_restoring_it_brings_it_back():
    from clausesight.drafting.working import hidden_additions
    cl = _tree()
    ed = Edits(added=[Added("Insurance", "x", "insurance", "under", cl[3].id)])   # under 15.3
    ed.removed.add(cl[0].id)                                                      # remove section 15
    w = working_contract(cl, ed)
    assert not any(x.provenance == "added" for x in w) and hidden_additions(w, ed) == [0]
    ed.removed.clear()
    w = working_contract(cl, ed)
    assert any(x.id == "added/insurance" for x in w) and hidden_additions(w, ed) == []


def test_export_places_and_indents_the_sub_clause():
    from clausesight.drafting.working import to_blocks
    cl = _tree()
    body, _ = to_blocks(working_contract(cl, Edits(added=[Added("Insurance", "x", "insurance", "under", cl[0].id)])))
    i = next(k for k, b in enumerate(body) if b.kind == "added")
    assert body[i].depth == 2 and body[i].text.startswith("15.4 Insurance.")
    assert body[i - 1].text.startswith("(b) second.") and body[i + 1].text.startswith("16. TERM.")
