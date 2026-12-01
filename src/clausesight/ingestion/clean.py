"""Stage 1 of Layer 1: PDF -> cleaned Document + per-line metadata.

Two jobs, and only these two:
  1. Get the text out, strip the furniture that repeats on every page.
  2. Emit the cues the splitter needs per line (boldness, indent, caps, page).

It deliberately makes NO decisions about clauses. Splitting is stage 2.

The cues in SourceLine come from the 5-contract survey (clausesight_learning/01):
bold works as a heading signal in Soupman but not Oasys (Courier, zero bold), where ALL-CAPS
plus a trailing period is the signal instead. So the splitter needs several cues, and stage 1's
job is to hand them over rather than to judge them.
"""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pdfplumber

from clausesight.models.clause import Document

PARSER_VERSION = "clean-0.1.0"

# A line is "furniture" if its digit-normalised form repeats on at least this share of pages.
# 0.4 rather than something near 1.0 because a legend can be missing from the cover page
# (MediWound: 21 of 22) and a scraper stamp can be absent from the last (Soupman: 47 of 47, but
# page numbers only 39 of 47).
FURNITURE_PAGE_RATIO = 0.4
FURNITURE_MIN_PAGES = 3
# How many lines at each end of a page to consider. 5, not 3: MediWound's confidentiality legend
# wraps to 3 lines AND sits above a page number, putting its first line 4th from the bottom.
# Window size is only a cheap guard -- the real protection against eating body text is the
# repetition threshold above, since real prose does not recur on 40% of pages.
FURNITURE_WINDOW = 5

_DIGITS = re.compile(r"\d+")
_WS = re.compile(r"\s+")
# A line that is nothing but a page number. Oasys puts these MID-TEXT, so they never appear in
# the top/bottom window that furniture detection looks at, and need their own rule.
_BARE_NUMBER = re.compile(r"^\s*\(?\s*(?:\d{1,4}|[ivxlcdm]{1,7})\s*\)?\s*$", re.IGNORECASE)
# A table-of-contents entry: text ending in a bare page number. Soupman's ToC has NO dot
# leaders ('4.2 Continuing Fees Payable to Us 4'), so the trailing number is the only cue.
_TOC_ENTRY = re.compile(r"\S\s+\d{1,4}$")
# ToC pages must be near the front: a fee table in an exhibit also ends lines in numbers.
TOC_MAX_PAGE_RATIO = 0.25
TOC_MIN_ENTRIES = 5
TOC_LINE_RATIO = 0.5


@dataclass(frozen=True)
class SourceLine:
    """One visual line of a document, with the cues stage 2 needs to classify it."""

    text: str
    page: int                 # 1-based PDF page
    char_start: int           # offset into Document.full_text
    char_end: int
    bold_fraction: float      # 0.0-1.0 of non-space chars in a bold face
    indent: float             # x0 of the leftmost char, in points
    word_count: int

    @property
    def all_bold(self) -> bool:
        # 0.6, not 0.95: the bold run is the heading TEXT, while the label prefix is usually
        # NOT bold. MediWound's '7.Liability and Indemnity' measures 0.91 and '14.Notices'
        # 0.70 -- a 0.95 threshold discarded almost every heading in that document.
        # Body prose stays far below this (Soupman body lines measure 0.00).
        return self.bold_fraction >= 0.6

    @property
    def is_upper(self) -> bool:
        letters = [c for c in self.text if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)


def _norm_key(text: str) -> str:
    """Digit-normalised form, so 'Page 3 of 48' and 'Page 4 of 48' collapse to one key."""
    return _DIGITS.sub("#", _WS.sub(" ", text.strip()))


def _bold_fraction(chars: list[dict]) -> float:
    visible = [c for c in chars if not c["text"].isspace()]
    if not visible:
        return 0.0
    # Embedded fonts carry a random subset prefix (CZXRKG+TimesNewRomanPS-BoldMT), so match on
    # substring, never equality.
    bold = sum(1 for c in visible if "bold" in c["fontname"].lower())
    return bold / len(visible)


def _raw_page_lines(pdf: pdfplumber.PDF) -> list[list[dict]]:
    """Per page, pdfplumber's own line grouping. Beats rounding y-coordinates by hand, which
    splits a line whose words sit a fraction of a point apart."""
    return [page.extract_text_lines() or [] for page in pdf.pages]


def find_furniture(page_lines: list[list[dict]]) -> set[str]:
    """Normalised keys of lines that repeat across pages: headers, footers, legends, and the
    `Source: SOUPMAN, INC., 8-K, 8/14/2015` stamp CUAD's scraper added (not contract text).

    Only the top and bottom FURNITURE_WINDOW lines of each page are considered, so a sentence
    that happens to recur in the body is not mistaken for a footer.
    """
    n_pages = len(page_lines)
    if n_pages == 0:
        return set()
    counts: Counter[str] = Counter()
    for lines in page_lines:
        texts = [ln["text"].strip() for ln in lines if ln["text"].strip()]
        window = texts[:FURNITURE_WINDOW] + texts[-FURNITURE_WINDOW:]
        for key in {_norm_key(t) for t in window}:   # set(): once per page, not once per line
            counts[key] += 1
    threshold = max(FURNITURE_MIN_PAGES, int(n_pages * FURNITURE_PAGE_RATIO))
    return {key for key, hits in counts.items() if hits >= threshold}


def find_toc_pages(page_lines: list[list[dict]]) -> set[int]:
    """1-based page numbers that are table of contents, to drop wholesale.

    Why this is not optional: a ToC entry parses as a perfectly good clause heading, so without
    this every numbered clause appears twice -- once as a stub, once real. The stub comes first,
    so it takes the canonical id and the real clause is pushed to dup_index 1. That silently
    corrupts every id in the document, and a retriever would happily return the stub.
    """
    n_pages = len(page_lines)
    if n_pages < 4:
        return set()
    limit = max(1, int(n_pages * TOC_MAX_PAGE_RATIO))
    toc: set[int] = set()
    for page_no, lines in enumerate(page_lines[:limit], start=1):
        texts = [ln["text"].strip() for ln in lines if ln["text"].strip()]
        if len(texts) < TOC_MIN_ENTRIES:
            continue
        hits = sum(1 for t in texts if _TOC_ENTRY.search(t))
        if hits >= TOC_MIN_ENTRIES and hits / len(texts) >= TOC_LINE_RATIO:
            toc.add(page_no)
    return toc


def _document_id(path: Path) -> str:
    """Readable, deterministic slug. Derived from the filename, so re-ingesting the same file
    yields the same Document.id and therefore the same Clause ids."""
    stem = path.stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    if len(stem) <= 80:
        return stem
    # Truncating alone collided on the CUAD corpus: 199 PDFs produced 190 ids, because long
    # SEC filenames share their first 80 chars ('...Co-Branding Agreement' vs '...Agreement2').
    # Colliding ids silently merged two contracts' clauses. A hash of the FULL stem keeps the
    # id readable, deterministic, and unique.
    digest = hashlib.sha1(stem.encode()).hexdigest()[:8]
    return f"{stem[:71]}-{digest}"


def extract(pdf_path: str | Path) -> tuple[Document, list[SourceLine]]:
    """PDF -> (Document with cleaned full_text, lines with offsets into that text).

    Offsets in the returned SourceLines index into Document.full_text, which is the CLEANED
    text. That pairing is the whole contract of this function: a Clause citation is only
    verifiable because something guarantees which string its offsets point into.
    """
    path = Path(pdf_path)
    source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    with pdfplumber.open(path) as pdf:
        page_count = len(pdf.pages)
        page_lines = _raw_page_lines(pdf)

    furniture = find_furniture(page_lines)
    toc_pages = find_toc_pages(page_lines)

    kept: list[SourceLine] = []
    parts: list[str] = []
    cursor = 0
    for page_no, lines in enumerate(page_lines, start=1):
        if page_no in toc_pages:
            continue
        for ln in lines:
            text = _WS.sub(" ", ln["text"].strip())
            if not text:
                continue
            if _norm_key(text) in furniture:
                continue
            if _BARE_NUMBER.match(text):      # mid-text page numbers (Oasys)
                continue
            chars = ln["chars"]
            parts.append(text)
            kept.append(
                SourceLine(
                    text=text,
                    page=page_no,
                    char_start=cursor,
                    char_end=cursor + len(text),
                    bold_fraction=_bold_fraction(chars),
                    indent=float(ln["x0"]),
                    word_count=len(text.split()),
                )
            )
            cursor += len(text) + 1           # +1 for the "\n" join below

    full_text = "\n".join(parts)
    doc = Document(
        id=_document_id(path),
        source_filename=path.name,
        source_sha256=source_sha256,
        page_count=page_count,
        full_text=full_text,
        parser_version=PARSER_VERSION,
        ingested_at=datetime.now(UTC),
    )
    # Cheap invariant: if this ever fails, every downstream citation is wrong.
    for line in kept:
        assert full_text[line.char_start : line.char_end] == line.text, line.text[:60]
    return doc, kept
