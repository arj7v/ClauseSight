"""Core data model: what Layers 2-6 query against.

Three decisions worth defending (each is marked DECISION below):
  1. Clause is the structural unit; the retrieval chunk is a separate Layer 2 object
     that points back via clause_id.
  2. IDs are derived from (document, part, printed path), never from autoincrement or text,
     so the Layer 6 eval set survives re-ingestion.
  3. Anything a model produced carries its source, so rule output and LLM output are never mixed up.

Risk flags are NOT on Clause: they are derived by Layer 5, versioned, and stored separately.
"""

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class DocPart(str, Enum):
    """Where in the document a clause lives. Needed because numbering restarts in exhibits
    (Oasys body 4.1 vs Exhibit A 4.1), so a printed number alone is not unique."""

    FRONT = "front"          # title, parties, recitals
    BODY = "body"
    EXHIBIT = "exhibit"      # exhibits, schedules, attachments, appendices


class ClauseType(str, Enum):
    """Closed vocabulary shared by contract clauses and the standards corpus.

    DECISION: closed enum, because retrieve_standards(clause_type) is a join key and Layer 5
    absence checks ("no LIMITATION_OF_LIABILITY clause exists") need a finite set to test against.
    OTHER = looked at it, no listed type fits. UNCLASSIFIED = not classified yet. They are
    different: Layer 5 must not treat unclassified clauses as evidence of absence.
    This is a STARTING list: trim or extend it, then map CUAD's 41 labels onto it in Layer 6.
    """

    DEFINITIONS = "definitions"
    LICENSE_GRANT = "license_grant"
    PAYMENT = "payment"
    TERM_AND_RENEWAL = "term_and_renewal"
    TERMINATION = "termination"
    WARRANTY = "warranty"
    INDEMNIFICATION = "indemnification"
    LIMITATION_OF_LIABILITY = "limitation_of_liability"
    CONFIDENTIALITY = "confidentiality"
    IP_OWNERSHIP = "ip_ownership"
    EXCLUSIVITY = "exclusivity"
    NON_COMPETE = "non_compete"
    NON_SOLICIT = "non_solicit"               # CUAD No-Solicit Of Employees 12% + Customers 7%
    AUDIT_RIGHTS = "audit_rights"             # CUAD 42% -- the biggest gap in the first draft
    REVENUE_SHARING = "revenue_sharing"       # CUAD Revenue/Profit Sharing 33%
    MINIMUM_COMMITMENT = "minimum_commitment"  # CUAD 32%
    POST_TERMINATION_SERVICES = "post_termination_services"  # CUAD 36%
    ROFR = "rofr"                             # CUAD Rofr/Rofo/Rofn 17%
    ASSIGNMENT = "assignment"
    FORCE_MAJEURE = "force_majeure"
    INSURANCE = "insurance"
    GOVERNING_LAW = "governing_law"
    DISPUTE_RESOLUTION = "dispute_resolution"
    NOTICES = "notices"
    BOILERPLATE = "boilerplate"
    OTHER = "other"
    UNCLASSIFIED = "unclassified"


Source = Literal["rule", "llm", "human"]


class NormalizedTerms(BaseModel):
    """Machine-comparable values pulled out of the prose.

    DECISION: lives on the clause so Layer 5 rules compare numbers, not text. "$1,000,000" and
    "one million dollars" must become the same Decimal, or deterministic flagging silently fails.
    None means "not found or not applicable", never zero or "unlimited".
    liability_uncapped is separate from the amount for exactly that reason: None cap + True
    uncapped is a finding; None cap + None uncapped is just unknown.
    """

    liability_cap_amount: Decimal | None = None
    liability_cap_currency: str | None = None        # ISO 4217, e.g. "USD"
    liability_uncapped: bool | None = None
    notice_period_days: int | None = None
    term_months: int | None = None
    auto_renews: bool | None = None
    payment_terms_days: int | None = None
    governing_law: str | None = None                 # jurisdiction, e.g. "New York"

    source: Source = "rule"                          # who produced these values
    extractor_version: str | None = None             # parser version or "model-id/prompt-v"


class CrossRef(BaseModel):
    """An edge to another clause. DECISION: modeled as data, not discarded, because
    'cap in 7.2 is undercut by the carve-out in 9.4' is a Layer 5 finding, and because
    resolution is where parsers go wrong (bare '5.1', lists '3.1, 5, 6 and 7.1', and
    'Section 1.15 of the TT Agreement', which points into a different contract)."""

    raw: str                                  # exact text as written, e.g. "Section 17(k)"
    target_path: tuple[str, ...] | None = None  # parsed path if it could be parsed
    target_id: str | None = None              # filled only once resolved to a Clause in THIS document
    external: bool = False                    # True if it points into another agreement


class Document(BaseModel, frozen=True):
    """One ingested contract. Owns the text that Clause offsets point into."""

    id: str                                   # stable slug derived from the source filename
    source_filename: str
    source_sha256: str                        # detects a changed source file on re-ingest
    page_count: int = Field(ge=1)
    full_text: str                            # CLEANED text; Clause.char_start/char_end index into this
    parser_version: str
    ingested_at: datetime


class Clause(BaseModel, frozen=True):
    """One structural unit of a contract. frozen: produced once, never mutated by later layers."""

    # --- identity -------------------------------------------------------------------------
    id: str                                   # see make_clause_id: derived, never autoincrement
    document_id: str

    # --- structure (Layer 1 output; Layer 2 builds context text; Layer 4 SQL filters) -----
    part: DocPart
    part_label: str | None = None             # "Exhibit A", "Attachment B"; None for body/front
    number: str | None = None                 # label as printed: "5.6.1", "(a)"; None if unnumbered
    section_path: tuple[str, ...]             # labels root -> this clause, own label last
    label_is_synthetic: bool = False          # True when the last path segment was NOT printed in the
                                              # document and the parser invented it. A citation must
                                              # never imply the document printed a synthetic label.

    # LABEL RULE (decided 2026-10-10, applies to the last segment of section_path).
    # Priority order, first match wins:
    #   1. The clause prints a number token -> use it verbatim.          label_is_synthetic=False
    #   2. No number, but the clause opens with a quoted defined term
    #      -> slug of that term.   e.g. MPLX 1 has 42 of these:          label_is_synthetic=True
    #         '"Barrel" means forty-two (42) U.S. gallons' -> "Barrel"
    #   3. Neither (recitals, WHEREAS paragraphs) -> positional label
    #      within the parent, "p<n>", n starting at 1.                   label_is_synthetic=True
    # Slug rules: strip straight AND curly quotes, collapse whitespace to "-", preserve case,
    # and reject the ID delimiters "|", "/", "#" (replace with "-") or make_clause_id breaks.
    # dup_index is assigned by the splitter, in document order, only when a (part, path) pair
    # repeats inside one document.
    parent_id: str | None = None              # DECISION: parent_id AND section_path. parent_id gives
                                              # "7.2 and all its children" via a join; the path gives
                                              # ancestors for embedding context with no recursion.
    ordinal: int = Field(ge=0)                # position in document order; stable sort key
    heading: str | None = None                # caption or run-in heading; None when the clause has none
    ancestor_headings: tuple[str, ...] = ()   # DECISION: stored, so Layer 2 can prepend "Article > heading"
                                              # to the embedded text without walking the tree.

    # --- text ------------------------------------------------------------------------------
    text: str                                 # cleaned clause text (furniture/page numbers stripped)
    has_redactions: bool = False              # "[***]" present: values may be missing, never infer them

    # --- citation (what lets a user verify rather than trust) -----------------------------
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    char_start: int = Field(ge=0)             # offsets into Document.full_text (the CLEANED text)
    char_end: int = Field(gt=0)

    # --- classification (Layer 5; Layer 4 query_clauses) ----------------------------------
    clause_type: ClauseType = ClauseType.UNCLASSIFIED
    type_source: Source | None = None         # None while UNCLASSIFIED
    type_confidence: float | None = Field(default=None, ge=0, le=1)  # only meaningful for llm
    classifier_version: str | None = None     # "model-id/prompt-v3": lets you distrust a batch later
    type_inherited_from: str | None = None    # id of the ANCESTOR whose heading supplied the type.
                                              # Set when a headless clause was classified from a
                                              # parent (e.g. 1.3.1 from "1.3 Our Reserved Rights").
                                              # Kept because inheritance is lossy: a carve-out
                                              # nested under an indemnity is not itself an
                                              # indemnity, so Layer 5 must be able to tell
                                              # "IS an indemnity" from "sits under one".

    # --- extracted values and graph edges (Layer 5) ----------------------------------------
    terms: NormalizedTerms = NormalizedTerms()
    cross_refs: tuple[CrossRef, ...] = ()

    @model_validator(mode="after")
    def _check_invariants(self) -> "Clause":
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        if self.page_end < self.page_start:
            raise ValueError("page_end must be >= page_start")
        if self.type_source is None and self.clause_type is not ClauseType.UNCLASSIFIED:
            raise ValueError("a classified clause must record type_source")
        if self.type_source != "llm" and self.type_confidence is not None:
            raise ValueError("type_confidence is only valid for llm-assigned types")
        if self.type_inherited_from is not None and self.type_source is None:
            raise ValueError("an inherited type must still record type_source")
        return self

    @property
    def path_str(self) -> str:
        """Human-readable ancestor path, e.g. '5 > 5.6 > 5.6.1'. Also the citation label."""
        return " > ".join(self.section_path)


def make_clause_id(
    document_id: str,
    part: DocPart,
    part_label: str | None,
    section_path: tuple[str, ...],
    dup_index: int = 0,
) -> str:
    """DECISION: derived from structure, not text. Cleaning rules and wording can change on
    re-ingest; where a clause sits in the document should not, so Layer 6 gold labels keep
    pointing at the same clause. Readable on purpose, so an eval-set diff is reviewable.
    dup_index disambiguates repeated identical paths in one part (set by the parser).
    """
    where = part.value if not part_label else f"{part.value}:{part_label.strip().lower().replace(' ', '-')}"
    base = f"{document_id}|{where}|{'/'.join(section_path)}"
    return base if dup_index == 0 else f"{base}#{dup_index + 1}"


class StandardClause(BaseModel, frozen=True):
    """A clause from the standards/template corpus (Layer 5 comparison target).

    DECISION: a separate model, not a shared one with nullable fields. A standard has no
    document, pages, offsets, parent tree, or risk context, and it has a source library and a
    jurisdiction. Sharing one class would make half the fields meaningless for each corpus.
    What IS shared on purpose: ClauseType (the join key) and NormalizedTerms (so compare_clauses
    compares like with like).
    """

    id: str
    source_library: str                       # where it came from; needed for attribution and licensing
    jurisdiction: str | None = None
    clause_type: ClauseType
    heading: str | None = None
    text: str
    terms: NormalizedTerms = NormalizedTerms()
