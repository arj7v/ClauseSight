"""The working contract: the one source of truth for every view of an edited contract.

working contract = original clauses - removed (with their sub-clauses) + edited wording + added clauses

Retrieval, risk flags, suggestions, the clause table, the header metrics and the PDF export all
read this list, so no view can disagree with another about what the contract currently says.

Why a separate WorkingClause instead of making added clauses `Clause` objects:
a `Clause` is something extracted from the source PDF. Its page range and character offsets are
required and are checked against the PDF text at ingest, which is what makes every citation
verifiable. An added clause has no location in the PDF. Making those fields optional on `Clause`
would weaken that guarantee for every clause in the system; fabricating them would be worse.
So the original `Clause` is untouched, and a WorkingClause *wraps* it (original / edited) or
stands alone with no location at all (added).
"""

import hashlib
import re
from dataclasses import dataclass
from typing import Literal

from clausesight.drafting.library import BY_KEY
from clausesight.drafting.render import (
    Block,
    Edits,
    _prefix_len,
    flat,
    next_section_number,
    removed_with_descendants,
    strip_signature,
)
from clausesight.ingestion.classify import classify_heading
from clausesight.models.clause import Clause, ClauseType, DocPart

Provenance = Literal["original", "edited", "added"]


@dataclass(frozen=True)
class WorkingClause:
    id: str
    section_path: tuple[str, ...]
    heading: str | None
    ancestor_headings: tuple[str, ...]
    text: str
    clause_type: ClauseType
    type_inherited_from: str | None
    provenance: Provenance
    source: Clause | None = None   # the PDF clause this came from; None for an added clause
    template: str | None = None    # added only: template key, or "custom"
    part: DocPart = DocPart.BODY   # body or exhibit; an addition inherits its anchor's part
    part_label: str | None = None
    added_index: int | None = None # added only: position in Edits.added (placement reorders the contract)

    # Location is read through `source`, so an added clause can only ever report None.
    @property
    def page_start(self) -> int | None:
        return self.source.page_start if self.source else None

    @property
    def page_end(self) -> int | None:
        return self.source.page_end if self.source else None

    @property
    def char_start(self) -> int | None:
        return self.source.char_start if self.source else None

    @property
    def char_end(self) -> int | None:
        return self.source.char_end if self.source else None

    @property
    def path_str(self) -> str:
        return " > ".join(self.section_path)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "clause"


# ---------------------------------------------------------------------------- numbering of additions
# Original clauses are never renumbered (cross-references like "Section 15.4" must stay valid), so
# an addition takes a number that cannot collide with -- or shift -- any existing one:
#   end of contract      -> next top-level number             (30)
#   sub-clause of X      -> X's next free child                (15.7, (d), or X.1 if X has none)
#   directly after X     -> an insert number, as in amendments (15.3A, 15.3B; after (b) -> (ba))
_DOTTED = re.compile(r"^\d+(?:\.\d+)*$")
_ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv",
          "xvi", "xvii", "xviii", "xix", "xx"]


def _next_letter(used: set[str], upper: bool) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if upper else "abcdefghijklmnopqrstuvwxyz"
    taken = [ch for ch in letters if ch in used]
    start = letters.index(taken[-1]) + 1 if taken else 0
    return next((ch for ch in letters[start:] if ch not in used), f"{letters[-1]}{len(used)}")


def child_label(parent: str, siblings: list[str]) -> str:
    """Label for a new last sub-clause of `parent`, given the labels of its existing children."""
    used = set(siblings)
    dotted = [int(x.rsplit(".", 1)[1]) for x in siblings
              if _DOTTED.match(x) and x.rsplit(".", 1)[0] == parent]
    if dotted:
        return next(f"{parent}.{k}" for k in range(max(dotted) + 1, 10_000) if f"{parent}.{k}" not in used)
    if any(len(x) > 1 and x in _ROMAN for x in siblings):                       # (i), (ii), (iii)
        return next((r for r in _ROMAN[_ROMAN.index(max((x for x in siblings if x in _ROMAN),
                                                          key=_ROMAN.index)) + 1:] if r not in used), "xxi")
    if any(len(x) == 1 and x.islower() for x in siblings):                       # (a), (b), (c)
        return _next_letter(used, upper=False)
    if any(len(x) == 1 and x.isupper() for x in siblings):                       # (A), (B)
        return _next_letter(used, upper=True)
    if _DOTTED.match(parent):                                                    # no children yet
        return f"{parent}.1"
    return "i" if len(parent) == 1 and parent.islower() else "a"


def insert_label(after: str, siblings: list[str]) -> str:
    """Label for a clause inserted directly after `after`, without renumbering what follows."""
    used = set(siblings)
    if re.match(r"^\d+(?:\.\d+)*[A-Z]?$", after):            # 15.3 -> 15.3A ; 15.3A -> 15.3B
        base, suffix = (after[:-1], after[-1]) if after[-1].isalpha() else (after, "")
        start = ord(suffix) + 1 if suffix else ord("A")
        return next(f"{base}{chr(c)}" for c in range(start, ord("Z") + 1) if f"{base}{chr(c)}" not in used)
    return next(f"{after}{chr(c)}" for c in range(ord("a"), ord("z") + 1) if f"{after}{chr(c)}" not in used)


def _added_text(label: str, depth: int, heading: str, body: str) -> str:
    """Typeset like the contract's own clauses: '30. INSURANCE. …', '15.7 Insurance. …', '(d) Insurance. …'."""
    if depth <= 1:
        return f"{label}. {heading.upper()}. {body}"
    if _DOTTED.match(label) or re.match(r"^\d+(?:\.\d+)*[A-Z]$", label):
        return f"{label} {heading}. {body}"
    return f"({label}) {heading}. {body}"


def _subtree_end(out: list["WorkingClause"], i: int) -> int:
    """Index just past clause i's last descendant (descendants follow it contiguously)."""
    x, j = out[i], i + 1
    while (j < len(out) and out[j].part == x.part and out[j].part_label == x.part_label
           and len(out[j].section_path) > len(x.section_path)
           and out[j].section_path[:len(x.section_path)] == x.section_path):
        j += 1
    return j


def _siblings(out: list["WorkingClause"], ref: "WorkingClause", parent_path: tuple[str, ...]) -> list[str]:
    return [w.section_path[-1] for w in out
            if w.part == ref.part and w.part_label == ref.part_label and w.section_path[:-1] == parent_path]


def working_contract(clauses: list[Clause], edits: Edits) -> list[WorkingClause]:
    """Pure function of (parsed clauses, edits). Never mutates either."""
    gone = removed_with_descendants(clauses, edits.removed)
    out: list[WorkingClause] = []
    for c in clauses:
        if c.id in gone:
            continue
        text = edits.text.get(c.id, c.text)
        out.append(WorkingClause(
            id=c.id, section_path=c.section_path, heading=c.heading,
            ancestor_headings=c.ancestor_headings, text=text, clause_type=c.clause_type,
            type_inherited_from=c.type_inherited_from,
            provenance="edited" if text != c.text else "original", source=c,
            part=c.part, part_label=c.part_label))

    # Added clauses, in the order they were added. The id is stable ("added/insurance"); the
    # printed number depends on placement. Ids must not shift when another addition is removed --
    # the same reason existing clauses are never renumbered.
    n_end = next_section_number(clauses)
    used: set[str] = set()
    for idx, a in enumerate(edits.added):
        tpl = BY_KEY.get(a.source)
        base = f"added/{a.source}" if tpl else f"added/custom/{_slug(a.heading)}"
        cid, k = base, 2
        while cid in used:
            cid, k = f"{base}-{k}", k + 1
        used.add(cid)
        # Type: from the template when there is one (so the reranker's type_match works);
        # otherwise the same Layer 1 heading rules that type every parsed clause.
        ctype = tpl.clause_type if tpl else (classify_heading(a.heading) or ClauseType.UNCLASSIFIED)
        heading = a.heading.strip()

        if a.position == "end" or a.anchor is None:
            label, path, ancestors, part, plabel, at = str(n_end), (str(n_end),), (), DocPart.BODY, None, None
            n_end += 1
        else:
            i = next((k for k, w in enumerate(out) if w.id == a.anchor), None)
            if i is None:
                continue   # anchor removed: the addition goes with it, like a sub-clause (and returns with it)
            x = out[i]
            if a.position == "under":
                label = child_label(x.section_path[-1], _siblings(out, x, x.section_path))
                path = (*x.section_path, label)
                ancestors = (*x.ancestor_headings, *((x.heading,) if x.heading else ()))
            else:   # "after"
                label = insert_label(x.section_path[-1], _siblings(out, x, x.section_path[:-1]))
                path, ancestors = (*x.section_path[:-1], label), x.ancestor_headings
            part, plabel, at = x.part, x.part_label, _subtree_end(out, i)
            if a.position == "after":
                # Skip earlier inserts after the same clause (15.3A before 15.3B) and their subtrees.
                ref = x.section_path[-1]
                while (at < len(out) and out[at].part == x.part
                       and out[at].section_path[:-1] == x.section_path[:-1]
                       and out[at].section_path[-1] != ref
                       and out[at].section_path[-1].startswith(ref)
                       and out[at].section_path[-1][len(ref):].isalpha()):
                    at = _subtree_end(out, at)

        w = WorkingClause(
            id=cid, section_path=path, heading=heading, ancestor_headings=ancestors,
            text=_added_text(label, len(path), heading, a.text.strip()), clause_type=ctype,
            type_inherited_from=None, provenance="added", source=None, template=a.source,
            part=part, part_label=plabel, added_index=idx)
        if at is None:
            out.append(w)
        else:
            out.insert(at, w)
    return out


def hidden_additions(working: list[WorkingClause], edits: Edits) -> list[int]:
    """Indexes into edits.added whose anchor is currently removed (so they are not in the contract)."""
    present = {w.id for w in working}
    return [i for i, a in enumerate(edits.added) if a.position != "end" and a.anchor not in present]


def fingerprint(working: list[WorkingClause]) -> str:
    """Cache key for the search index. Covers every field the index reads (id, text, type,
    heading, ancestors, section path), so any edit that could change a ranking changes the key,
    and an unchanged contract always gives the same key. Removal is covered by absence."""
    rows = sorted((w.id, w.text, w.clause_type.value, w.heading or "", w.ancestor_headings, w.section_path)
                  for w in working)
    return hashlib.sha1(repr(rows).encode()).hexdigest()


def to_blocks(working: list[WorkingClause]) -> tuple[list[Block], list[Block]]:
    """The PDF export's view of the working contract: (body blocks incl. added, exhibit blocks).
    Signature pages are cut only from unedited body text; a user's own wording is kept verbatim."""
    body, exhibits = [], []
    last_part = None
    for w in working:
        if w.provenance == "added":
            text = flat(w.text)
            blk = Block("added", max(1, len(w.section_path)), text, _prefix_len(text, w.heading))
            (body if w.part is DocPart.BODY else exhibits).append(blk)
            continue
        c = w.source
        text = flat(w.text)
        if c.part is DocPart.BODY and w.provenance == "original":
            text, _ = strip_signature(text)   # replaced by the clean signature block
        if not text:
            continue
        blk = Block("clause", max(1, len(c.section_path)), text, _prefix_len(text, c.heading), c.id)
        if c.part is DocPart.BODY:
            body.append(blk)
        else:
            label = c.part_label or c.part.value.upper()
            if label != last_part:
                exhibits.append(Block("part", 0, label.upper()))
                last_part = label
            if c.label_is_synthetic and c.parent_id is None and flat(c.text).upper() == label.upper():
                continue   # the part container just repeats the part heading
            exhibits.append(blk)
    return body, exhibits


def apply_table_changes(edits: Edits, changes: dict, row_ids: list[str], added_index: dict[str, int]) -> None:
    """Apply the clause table's tick/untick changes to `edits` (the source of truth).

    `changes` is st.data_editor's `edited_rows`: {row position: {column: new value}}. It is
    cumulative while the table's shape is unchanged, so this must be idempotent -- applying the
    same changes twice leaves the same result. Unticking an added row deletes that addition.
    `added_index` maps an added clause's id to its position in edits.added: placement reorders
    the contract, so table order and edit order are not the same thing."""
    for row, change in changes.items():
        if "include" not in change:
            continue
        rid = row_ids[int(row)]
        if rid in added_index:
            if not change["include"]:
                del edits.added[added_index[rid]]
                return   # positions shift after a deletion; the rerun rebuilds them
        elif change["include"]:
            edits.removed.discard(rid)
        else:
            edits.removed.add(rid)
