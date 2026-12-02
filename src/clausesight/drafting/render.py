"""Assemble an edited contract and typeset it as a traditional contract PDF.

Decisions:
  - Existing clauses keep their printed numbers. Renumbering after a removal would break the
    contract's own cross-references ("subject to Section 12.3") and the clause ids citations use.
  - Removing a clause removes its sub-clauses: a "(b)" without its section is meaningless.
  - Added clauses are numbered after the last top-level body section and placed before the
    signature block; exhibits stay after the signature block, as in the source contract.
  - Typesetting is deliberately plain: Times, justified, 1-inch margins, bold run-in headings,
    "Page X of Y". The text of existing clauses is the contract's own text, never rewritten.
"""

import io
import re
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFError, TTFont
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from clausesight.models.clause import Clause, DocPart

_WS = re.compile(r"\s+")
# Some SEC filings encode ';' as U+037E GREEK QUESTION MARK. It looks identical but no Latin font
# draws it, so it is mapped back here. (Layer 1 passes it through unchanged; harmless for retrieval,
# whose tokenizer ignores punctuation.)
_CHARMAP = str.maketrans({"\u037e": ";", "\u00a0": " "})
# Where a contract's own signature page starts inside its last clauses.
_SIGNATURE = re.compile(r"IN WITNESS WHEREOF|[A-Z][A-Z0-9&.,'\u2019\- ]{3,}?\s+(?:Per|By)\s*:")
_TITLE_LINE = re.compile(r"\bAGREEMENT\b", re.IGNORECASE)
_STAMP = re.compile(r"^(exhibit\s+[\w.\-]+|execution (copy|version)|confidential\b.*)$", re.IGNORECASE)
_END = r"(?:\s*\(|,\s+(?:an?|the)\s|,\s*having\b|,?\s*with\s+its\b|\s*an\s+individual\b|\s+\band\b|$)"
_PARTIES = re.compile(r"\bbetween\s+(.+?)" + _END + r".*?\band\s+(.+?)" + _END, re.IGNORECASE | re.DOTALL)
_NOT_TITLE = re.compile(r"^(exhibits?|schedules?|annex|appendix|attachments?|table of contents)\b|\d\s*$", re.IGNORECASE)
_LABEL = re.compile(r"^(ARTICLE\s+\S+|SECTION\s+[\d.]+|\(?[0-9A-Za-z]{1,6}(?:\.[0-9A-Za-z]+)*\)?\.?)\s*")


@dataclass(frozen=True)
class Added:
    heading: str
    text: str
    source: str = "custom"          # template key, or "custom"
    position: str = "end"           # "end" | "under" (last sub-clause of anchor) | "after" (right after anchor)
    anchor: str | None = None       # clause id the placement is relative to; None for "end"


@dataclass
class Edits:
    removed: set[str] = field(default_factory=set)     # clause ids the user removed
    text: dict[str, str] = field(default_factory=dict)  # clause id -> replacement text
    added: list[Added] = field(default_factory=list)


@dataclass(frozen=True)
class Block:
    kind: str                # "clause" | "added" | "part"
    depth: int
    text: str
    bold_prefix: int = 0     # length of the run-in label/heading to set in bold
    clause_id: str | None = None


def flat(text: str) -> str:
    return _WS.sub(" ", text.translate(_CHARMAP)).strip()


def strip_signature(text: str) -> tuple[str, bool]:
    """Cut a clause at the start of the contract's own signature page, if it contains one."""
    m = _SIGNATURE.search(text)
    return (text[:m.start()].rstrip(), True) if m else (text, False)


def front_matter(full_text: str, clauses: list[Clause]) -> tuple[str, str, str, str]:
    """Defaults for the editor: (title, preamble, party_a, party_b), all taken from the text that
    precedes the first clause. Every value is shown to the user as editable, never trusted."""
    first = min((c.char_start for c in clauses), default=0)
    lines = [ln.strip() for ln in full_text[:first].splitlines() if ln.strip()]
    lines = [ln for ln in lines if not _STAMP.match(ln)]
    cands = [i for i, ln in enumerate(lines) if _TITLE_LINE.search(ln) and not _NOT_TITLE.search(ln)]
    upper = [i for i in cands if lines[i].upper() == lines[i]]
    ti = (upper or cands or [None])[0]
    title = lines[ti] if ti is not None else "Agreement"
    preamble = flat(" ".join(lines[ti + 1:] if ti is not None else lines))
    m = _PARTIES.search(preamble)
    a, b = (flat(m.group(1)).rstrip(",;"), flat(m.group(2)).rstrip(",;")) if m else ("[Party A]", "[Party B]")
    return flat(title), preamble, a[:80], b[:80]


def removed_with_descendants(clauses: list[Clause], removed: set[str]) -> set[str]:
    out = set(removed)
    changed = True
    while changed:                       # parents precede children, but don't rely on it
        changed = False
        for c in clauses:
            if c.parent_id in out and c.id not in out:
                out.add(c.id)
                changed = True
    return out


def next_section_number(clauses: list[Clause]) -> int:
    nums = [int(m.group()) for c in clauses
            if c.part is DocPart.BODY and c.parent_id is None and c.number
            and (m := re.match(r"\d+", c.number))]
    if nums:
        return max(nums) + 1
    return sum(1 for c in clauses if c.part is DocPart.BODY and c.parent_id is None) + 1


def _prefix_len(text: str, heading: str | None) -> int:
    head = text[:200]
    if heading:
        i = head.upper().find(heading.upper())
        if 0 <= i <= 25:
            end = i + len(heading)
            return end + 1 if text[end:end + 1] in ".:" else end
    m = _LABEL.match(text)
    return len(m.group().rstrip()) if m else 0


def assemble(clauses: list[Clause], edits: Edits) -> tuple[list[Block], list[Block]]:
    """Returns (body blocks incl. added clauses, exhibit blocks). Kept for callers and tests;
    it goes through the working contract, so the PDF and the app can never disagree."""
    from clausesight.drafting.working import to_blocks, working_contract  # avoid an import cycle
    return to_blocks(working_contract(clauses, edits))


# ------------------------------------------------------------------------------- typesetting
def _fonts() -> tuple[str, str]:
    """System Times New Roman (wide character coverage) if present, else the PDF base-14 Times."""
    d = Path("/System/Library/Fonts/Supplemental")
    reg, bold = d / "Times New Roman.ttf", d / "Times New Roman Bold.ttf"
    if reg.exists() and bold.exists():
        try:
            pdfmetrics.registerFont(TTFont("TNR", str(reg)))
            pdfmetrics.registerFont(TTFont("TNR-Bold", str(bold)))
            pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-Bold", italic="TNR",
                                          boldItalic="TNR-Bold")
            return "TNR", "TNR-Bold"
        except (OSError, TTFError):   # unreadable font file: fall back to base-14 Times
            return "Times-Roman", "Times-Bold"
    return "Times-Roman", "Times-Bold"


FONT, FONT_BOLD = _fonts()
_BASE = {"fontName": FONT, "fontSize": 11, "leading": 15}
TITLE = ParagraphStyle("title", fontName=FONT_BOLD, fontSize=14, leading=18, alignment=TA_CENTER,
                       spaceAfter=14)
PREAMBLE = ParagraphStyle("pre", **_BASE, alignment=TA_JUSTIFY, spaceAfter=8)
PART = ParagraphStyle("part", fontName=FONT_BOLD, fontSize=12, leading=16, alignment=TA_CENTER,
                      spaceBefore=6, spaceAfter=12)
SIG = ParagraphStyle("sig", **_BASE)


def _clause_style(depth: int) -> ParagraphStyle:
    indent = 0.0 if depth <= 1 else 0.4 * inch * (depth - 1)
    return ParagraphStyle(f"c{depth}", **_BASE, alignment=TA_JUSTIFY, leftIndent=indent,
                          spaceBefore=6 if depth <= 1 else 2, spaceAfter=4)


def _para(b: Block) -> Paragraph:
    head, rest = escape(b.text[:b.bold_prefix]), escape(b.text[b.bold_prefix:])
    return Paragraph((f"<b>{head}</b>" if head else "") + rest, _clause_style(b.depth))


def _signature_block(party_a: str, party_b: str) -> Table:
    """One row per line, so both columns stay aligned when a party name wraps."""
    line = "_" * 30
    rows = [[Paragraph(f"<b>{escape(party_a.upper())}</b>", SIG), Paragraph(f"<b>{escape(party_b.upper())}</b>", SIG)]]
    rows += [[Paragraph(f"{lbl}: {line}", SIG)] * 2 for lbl in ("By", "Name", "Title", "Date")]
    t = Table(rows, colWidths=[3.15 * inch, 3.15 * inch])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "BOTTOM"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, 0), 18), ("TOPPADDING", (0, 1), (-1, -1), 6)]))
    return t


def render_pdf(title: str, preamble: str, party_a: str, party_b: str,
               body: list[Block], exhibits: list[Block]) -> bytes:
    def story() -> list:                 # fresh flowables per pass: reportlab mutates them
        out: list = [Paragraph(escape(title.upper()), TITLE)]
        for para in filter(None, (p.strip() for p in preamble.split("\n\n"))):
            out.append(Paragraph(escape(flat(para)), PREAMBLE))
        out.append(Spacer(1, 6))
        out += [_para(b) for b in body]
        out += [Spacer(1, 14),
                Paragraph("IN WITNESS WHEREOF, the Parties have caused this Agreement to be executed by "
                          "their duly authorised representatives as of the Effective Date.", PREAMBLE),
                Spacer(1, 14), KeepTogether(_signature_block(party_a, party_b))]
        for b in exhibits:
            out += [PageBreak(), Paragraph(escape(b.text), PART)] if b.kind == "part" else [_para(b)]
        return out

    def build(total: int | None) -> tuple[bytes, int]:
        buf = io.BytesIO()

        def on_page(canvas, doc):
            canvas.saveState()
            canvas.setFont(FONT, 9)
            label = f"Page {doc.page} of {total}" if total else f"Page {doc.page}"
            canvas.drawCentredString(A4[0] / 2, 0.6 * inch, label)
            canvas.restoreState()

        d = SimpleDocTemplate(buf, pagesize=A4, leftMargin=inch, rightMargin=inch, topMargin=inch,
                              bottomMargin=inch, title=title, author="", subject="", creator="")
        d.build(story(), onFirstPage=on_page, onLaterPages=on_page)
        return buf.getvalue(), d.page

    # Two passes: the first counts pages so the footer can print "Page X of Y".
    _, pages = build(None)
    pdf, _ = build(pages)
    return pdf
