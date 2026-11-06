"""Stage 2 of Layer 1: cleaned lines -> Clause tree.

THE CENTRAL DESIGN DECISION is depth inference (see `_depth_of` and `ShapeRegistry`).
Everything else here is supporting mechanics.

The problem: a label's shape does not tell you its depth, because the same token means
different things in different documents (measured in clausesight_learning/01):

    Ideanomics   1.  -> (a) -> i.                  so "(a)" is depth 2
    Soupman      1.  -> 1.1 -> 1.1.1 -> (a)        so "(a)" is depth 4
    Oasys        1.  -> 1.1, with "(i)" inline     so "(a)" is not a clause start at all

So depth cannot be a lookup table. It is *learned per document*, anchored by the one label
family that is self-describing: dotted decimals, where 5.6.1 has three components and is
therefore unambiguously depth 3.
"""

import re

from clausesight.ingestion.clean import SourceLine
from clausesight.models.clause import (
    Clause,
    CrossRef,
    DocPart,
    Document,
    make_clause_id,
)

SPLITTER_VERSION = "split-0.1.0"

# --- label grammar -----------------------------------------------------------------------
# Order matters: the first pattern that matches wins, so more specific forms come first.
# Note \.? and the absent trailing \s in the dotted pattern: MediWound glues the number to the
# text ('1.1"Affiliate" means', '1.Definitions', '5.6Sampling'). A pattern that required
# whitespace found ZERO two-level numbers in a document that has dozens.
_LABEL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("article", re.compile(r"^(ARTICLE\s+(?:[IVXLCDM]+|\d+))\b\.?", re.IGNORECASE)),
    ("section", re.compile(r"^(SECTION\s+\d+(?:\.\d+)*)\b\.?", re.IGNORECASE)),
    # Three dotted patterns, in this order, each guarding a real failure seen in the corpus:
    #  1. Amendment inserts (MediWound has 7, 7A, 7B). The letter suffix REQUIRES a following
    #     period, or '5.6Sampling' parses as label '5.6S' -- the suffix eats glued text.
    #  2. Multi-component labels are unambiguous and need no trailing period ('2.1 This...').
    #  3. A SINGLE component MUST have a period, or '42 Hayarkon Street, Yavne, Israel' parses
    #     as clause 42 and an address becomes a clause. Real top-level headings all carry it
    #     ('1.Definitions', '1. LICENSE').
    ("dotted", re.compile(r"^(\d+(?:\.\d+)*[A-Z])\.(?=\s|\D|$)")),
    ("dotted", re.compile(r"^(\d+(?:\.\d+)+)\.?(?=\s|\D|$)")),
    ("dotted", re.compile(r"^(\d+)\.(?=\s|\D|$)")),
    ("paren_roman_lower", re.compile(r"^\((x{0,3}(?:ix|iv|v?i{1,3}))\)")),
    ("paren_alpha_lower", re.compile(r"^\(([a-z])\)")),
    ("paren_alpha_upper", re.compile(r"^\(([A-Z])\)")),
    ("roman_lower_dot", re.compile(r"^(x{0,3}(?:ix|iv|v?i{1,3}))\.(?=\s)")),
    ("alpha_upper_dot", re.compile(r"^([A-Z])\.(?=\s)")),
]

# Words that, right after a label, mean the "label" is really a wrapped cross-reference:
#   "...contrary to the terms of" / "Section 12 of this Agreement."
_CONTINUATION = re.compile(
    r"^(of|and|or|hereof|above|below|through|to|shall|above\.|hereto)\b", re.IGNORECASE
)
_TERMINAL_PUNCT = (".", ":", ";", "!", "?", '"', "”")

# The identifier is REQUIRED, not optional: a bare 'ATTACHMENTS' line is a section header, and
# treating it as a part boundary flipped Soupman's entire 40-page body to DocPart.EXHIBIT.
# Every real part marker in the sample carries one ('EXHIBIT A', 'Attachment B', 'Exhibit 1.13').
# The identifier must look like an identifier -- a letter, or digits with optional dots
# ('EXHIBIT A', 'Exhibit 1.13', 'Attachment B'). A looser \w+ matched the 'OF' in
# 'SCHEDULE OF PRINCIPALS' and produced the part label 'SCHEDULE OF'.
_PART_MARKER = re.compile(
    r"^(EXHIBIT|SCHEDULE|ANNEX|APPENDIX|ATTACHMENT)\s+([A-Z]|\d+(?:\.\d+)*)\b", re.IGNORECASE
)
_QUOTE_OPEN = ("“", '"')
_DEFINED_TERM = re.compile(r'^[“"]([^”"]{1,80})[”"]')

_XREF = re.compile(
    r"\b(Sections?|Articles?|Exhibits?|Schedules?|Appendix|Appendices|Attachments?)\s+"
    r"([A-Z0-9][\w.()\-]*)",
)
_XREF_EXTERNAL = re.compile(r"\bof\s+the\s+[A-Z][\w\s]{0,40}?Agreement\b")


# --- label parsing -----------------------------------------------------------------------


class Label:
    """A parsed label token plus what followed it on the line."""

    __slots__ = ("kind", "raw", "remainder")

    def __init__(self, kind: str, raw: str, remainder: str) -> None:
        self.kind = kind
        self.raw = raw
        self.remainder = remainder

    @property
    def shape(self) -> str:
        """Canonical shape key. Dotted labels encode their own depth, so the component count
        is part of the key: '5.6.1' -> 'dotted:3'."""
        if self.kind == "dotted":
            return f"dotted:{self.raw.count('.') + 1}"
        return self.kind

    @property
    def dotted_depth(self) -> int | None:
        return self.raw.count(".") + 1 if self.kind == "dotted" else None


def parse_label(text: str) -> Label | None:
    """Pull a label token off the front of a line, or return None."""
    for kind, pattern in _LABEL_PATTERNS:
        m = pattern.match(text)
        if m:
            return Label(kind, m.group(1).strip(), text[m.end() :].lstrip())
    return None


# --- clause-start detection --------------------------------------------------------------


def is_clause_start(line: SourceLine, prev: SourceLine | None, label: Label | None) -> bool:
    """Does this line begin a new clause?

    Three cues, because no single one works across the corpus: bold is decisive in Soupman but
    Oasys is entirely Courier with zero bold, where ALL-CAPS-then-period is the signal instead.
    """
    if label is None:
        return False

    # Reject wrapped cross-references: the previous line ran on mid-sentence AND what follows
    # the label continues that sentence. 'Section 12 of this Agreement.' is not clause 12.
    ran_on = prev is not None and not prev.text.rstrip().endswith(_TERMINAL_PUNCT)
    if ran_on and (not label.remainder or _CONTINUATION.match(label.remainder)):
        return False
    # ',' or lowercase straight after a label is continuation, not a heading: '4.1, HSNS's sole'
    if label.remainder[:1] in {",", ";", ")"}:
        return False
    if ran_on and label.remainder[:1].islower():
        return False

    if line.all_bold or line.is_upper:
        return True
    # A capital letter or an opening quote after the label: '2.1 This Agreement...',
    # '1.1"Affiliate" means...'
    return label.remainder[:1].isupper() or label.remainder[:1] in _QUOTE_OPEN


# --- THE CENTRAL DECISION: depth inference ----------------------------------------------


class ShapeRegistry:
    """Learns, per document, what depth each non-dotted label shape sits at.

    Why it has to be learned: '(a)' is depth 2 in Ideanomics and depth 4 in Soupman. A global
    table would be wrong for one of them, and silently -- the clause tree would just come out
    the wrong shape, with no error.

    The rule: the FIRST time a shape appears, it is one level below whatever clause encloses
    it. That reading is then fixed for the rest of the document, so later occurrences of the
    same shape land at a consistent depth even where the enclosing context differs.

    Dotted labels never enter the registry: they are self-describing and act as the anchor
    that makes the inference reliable.
    """

    def __init__(self) -> None:
        self._depths: dict[str, int] = {}

    def depth_for(self, shape: str, enclosing_depth: int) -> int:
        if shape not in self._depths:
            self._depths[shape] = enclosing_depth + 1
        return self._depths[shape]

    def reset(self) -> None:
        """Called on a part boundary. Exhibit numbering is independent of the body's: Oasys
        Exhibit A restarts at '1.0 ORDER FORM EFFECTIVE DATE'."""
        self._depths.clear()

    def snapshot(self) -> dict[str, int]:
        return dict(self._depths)


def _depth_of(label: Label, stack_depth: int, registry: ShapeRegistry) -> int:
    """Resolve a label to a 1-based depth.

    Dotted: component count, taken at face value but clamped so it cannot skip a level.
    Oasys Exhibit A opens at '1.0' (two components) with no '1.' above it; without the clamp
    the clause would claim a parent that does not exist.
    """
    dotted = label.dotted_depth
    if dotted is not None:
        return min(dotted, stack_depth + 1)
    return registry.depth_for(label.shape, stack_depth)


# --- heading, defined term, cross-refs ---------------------------------------------------

_HEADING_MAX_CHARS = 90


def extract_heading(line: SourceLine, label: Label) -> str | None:
    """Three heading flavours were observed; this handles two and returns None for the third.

      standalone   '1.2 Non-Exclusive Grant'            (whole line is the heading)
      run-in       '1.1 OUTSOURCING LICENSE. Subject…'  (heading ends at the first period)
      none         '2.1 This Agreement is effective…'   (MPLX subsections have no heading)
    """
    rest = label.remainder
    if not rest:
        return None
    if (line.all_bold or line.is_upper) and len(rest) <= _HEADING_MAX_CHARS:
        return rest.rstrip(".").strip() or None
    # A heading that IS the whole remainder, ending in a period with nothing after it:
    # Ideanomics writes '1. Definitions.' and '2. Rights Granted.'. Splitting on ". " finds no
    # separator, so these returned None -- leaving their children with no ancestor heading to
    # inherit, which drove that document to 81% unclassified.
    whole = rest.rstrip()
    if (
        whole.endswith(".")
        and ". " not in whole
        and len(whole) <= _HEADING_MAX_CHARS
        and (whole[:-1].istitle() or whole[:-1].isupper())
    ):
        return whole[:-1].strip() or None

    head, sep, _ = rest.partition(". ")
    if sep and len(head) <= _HEADING_MAX_CHARS and head == head.upper() and any(c.isalpha() for c in head):
        return head.strip()          # Oasys: ALL-CAPS run-in heading
    if sep and len(head) <= 60 and head.istitle():
        return head.strip()          # Ideanomics: '(a) License Grant. In exchange…'
    return None


def extract_defined_term(text: str) -> str | None:
    """MPLX's 42 definitions are unnumbered and open with the quoted term. Used for label
    rule 2 and worth storing in its own right: BM25 needs exact matches on defined terms like
    'Force Majeure' that semantic search misses."""
    m = _DEFINED_TERM.match(text)
    return m.group(1).strip() if m else None


def slug_label(term: str) -> str:
    """'|', '/' and '#' are the make_clause_id delimiters, so a term containing one would
    corrupt the id silently. Case is preserved so 'Barrel' and 'barrel' stay distinct."""
    s = re.sub(r"[\s]+", "-", term.strip())
    s = re.sub(r"[|/#]", "-", s)
    return re.sub(r"-{2,}", "-", s).strip("-")[:60]


def extract_cross_refs(text: str) -> tuple[CrossRef, ...]:
    """References are kept as data, not discarded: 'the cap in 7.2 is undercut by the carve-out
    in 9.4' is a Layer 5 finding that needs the edge. `external` marks a reference pointing out
    of this document -- MediWound writes 'Section 1.15 of the TT Agreement' inside its own 1.15,
    so resolving it locally would land on the wrong clause."""
    refs: list[CrossRef] = []
    seen: set[str] = set()
    for m in _XREF.finditer(text):
        raw = m.group(0)
        if raw in seen:
            continue
        seen.add(raw)
        tail = text[m.end() : m.end() + 60]
        refs.append(
            CrossRef(
                raw=raw,
                target_path=tuple(m.group(2).rstrip(".,;").split(".")),
                external=bool(_XREF_EXTERNAL.match(tail.lstrip())),
            )
        )
    return tuple(refs)


# --- the driver ---------------------------------------------------------------------------


def _part_marker(line: SourceLine, label: Label | None) -> str | None:
    """An exhibit/schedule heading. Must be a short standalone line, or 'Exhibit A' mentioned
    mid-sentence would start a spurious part."""
    if label is not None or line.word_count > 6:
        return None
    m = _PART_MARKER.match(line.text)
    return m.group(0).strip() if m else None


class _Open:
    """A clause whose text is still being accumulated."""

    __slots__ = ("depth", "end", "heading", "label", "line", "page_end", "path", "shape", "term", "texts")

    def __init__(self, label: str, shape: str, depth: int, path: tuple[str, ...],
                 line: SourceLine, heading: str | None, term: str | None) -> None:
        self.label, self.shape, self.depth, self.path = label, shape, depth, path
        self.line, self.heading, self.term = line, heading, term
        self.texts = [line.text]
        self.end = line.char_end
        self.page_end = line.page


def split_clauses(doc: Document, lines: list[SourceLine]) -> list[Clause]:
    """Walk the lines once, maintaining a stack of ancestors. Emits clauses in document order."""
    registry = ShapeRegistry()
    stack: list[_Open] = []
    done: list[tuple[_Open, DocPart, str | None, bool]] = []
    meta: dict[int, tuple[DocPart, str | None, bool]] = {}
    part: DocPart = DocPart.FRONT
    part_label: str | None = None
    seen_first_clause = False

    def flush(depth: int) -> None:
        while len(stack) >= depth:
            frame = stack.pop()
            p, pl, syn = meta[id(frame)]
            done.append((frame, p, pl, syn))

    prev: SourceLine | None = None
    for line in lines:
        label = parse_label(line.text)

        marker = _part_marker(line, label)
        if marker is not None and seen_first_clause:
            flush(1)
            registry.reset()
            part, part_label = DocPart.EXHIBIT, marker
            # LABEL RULE 3: open a container clause for the part itself, with a positional
            # synthetic label. Without it, an exhibit whose content carries no labels at all
            # (Soupman's Attachment A: 'MASTER TERRITORY: North America') attaches to an empty
            # stack and is silently dropped -- substantive content lost with no error.
            container = _Open("p1", "part_container", 1, ("p1",), line, marker, None)
            meta[id(container)] = (part, part_label, True)
            stack.append(container)
            prev = line
            continue

        synthetic = False
        own: str | None = None
        shape: str | None = None
        heading: str | None = None
        term: str | None = None

        if is_clause_start(line, prev, label):
            assert label is not None
            own, shape = label.raw, label.shape
            heading = extract_heading(line, label)
            term = extract_defined_term(label.remainder)
        else:
            # LABEL RULE 2: an unnumbered clause that opens with a quoted defined term.
            # MPLX has 42 of these under '1. Definitions' with no labels of their own.
            # They go through the SAME depth machinery: the registry learns that the shape
            # 'defined_term' sits one level below whatever encloses its first occurrence.
            term = extract_defined_term(line.text)
            new_para = prev is None or prev.text.rstrip().endswith(_TERMINAL_PUNCT)
            if term and new_para and stack:
                own, shape, synthetic = slug_label(term), "defined_term", True
            else:
                if stack:
                    top = stack[-1]
                    top.texts.append(line.text)
                    top.end = line.char_end
                    top.page_end = line.page
                prev = line
                continue

        if not seen_first_clause:
            part, part_label = DocPart.BODY, None
            seen_first_clause = True

        depth = (
            _depth_of(label, len(stack), registry)
            if label is not None and not synthetic
            else registry.depth_for(shape, len(stack))
        )
        flush(depth)

        parent_path = tuple(f.label for f in stack)
        frame = _Open(own, shape, depth, parent_path + (own,), line, heading, term)
        meta[id(frame)] = (part, part_label, synthetic)
        stack.append(frame)
        prev = line

    flush(1)

    out: list[Clause] = []
    dup: dict[tuple[str, str], int] = {}
    for frame, p, pl, synthetic in sorted(done, key=lambda d: d[0].line.char_start):
        key = (f"{p.value}:{pl or ''}", "/".join(frame.path))
        idx = dup.get(key, 0)
        dup[key] = idx + 1
        text = " ".join(frame.texts)
        out.append(
            Clause(
                id=make_clause_id(doc.id, p, pl, frame.path, idx),
                document_id=doc.id,
                part=p,
                part_label=pl,
                number=None if synthetic else frame.label,
                section_path=frame.path,
                label_is_synthetic=synthetic,
                parent_id=(
                    make_clause_id(doc.id, p, pl, frame.path[:-1])
                    if len(frame.path) > 1
                    else None
                ),
                ordinal=len(out),
                heading=frame.heading,
                text=text,
                has_redactions="[***]" in text,
                page_start=frame.line.page,
                page_end=frame.page_end,
                char_start=frame.line.char_start,
                char_end=frame.end,
                cross_refs=extract_cross_refs(text),
            )
        )
    return out
