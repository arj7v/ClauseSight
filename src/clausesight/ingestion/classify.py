"""Stage 3 of Layer 1: assign ClauseType to each Clause.

Two-tier by design, because the measured signal is uneven (clausesight_learning/03):
only 42% of clauses carry their own heading, another 48% can inherit one from an ancestor,
and ~10% have none anywhere in their ancestry.

  Tier 1  heading keyword rules   -- deterministic, high precision, type_source="rule"
  Tier 2  LLM                     -- for what tier 1 leaves, type_source="llm" + confidence
                                     INTERFACE ONLY: see ClauseClassifier. Not implemented.

Why rules first rather than LLM-for-everything: a regex that matches "INDEMNIFICATION" in a
heading is free, reproducible, and needs no provenance caveat. Spending an LLM call on it would
add cost, latency and non-determinism for no accuracy gain. The LLM earns its place only on the
clauses where the deterministic signal is actually absent.

Headings often name the type outright: MediWound's are literally "Confidentiality",
"Termination", "Assignment", "Governing Law and Disputes", "Liability and Indemnity".
"""

import re
from typing import Protocol

from clausesight.models.clause import Clause, ClauseType

CLASSIFIER_VERSION = "rules-0.1.0"

# Keyword -> type. Order matters: the FIRST match wins, so narrower patterns come first.
# "post-termination" must precede "terminat", or it is swallowed by TERMINATION.
# Patterns are matched against the lowercased heading with word boundaries where it matters.
_RULES: list[tuple[re.Pattern[str], ClauseType]] = [
    (re.compile(r"post[- ]?termination|surviv"), ClauseType.POST_TERMINATION_SERVICES),
    (re.compile(r"limitation of (consequential |)damages|limitation of liab|cap on liab"
                r"|uncapped|liquidated damages|consequential damages"),
     ClauseType.LIMITATION_OF_LIABILITY),
    (re.compile(r"indemnif|indemnit|hold harmless"), ClauseType.INDEMNIFICATION),
    (re.compile(r"\bdefinition|defined terms"), ClauseType.DEFINITIONS),
    (re.compile(r"governing law|choice of law|applicable law"), ClauseType.GOVERNING_LAW),
    (re.compile(r"dispute|arbitrat|mediation|covenant not to sue|jurisdiction|venue"),
     ClauseType.DISPUTE_RESOLUTION),
    (re.compile(r"confidential|non[- ]?disclosure|proprietary information"),
     ClauseType.CONFIDENTIALITY),
    (re.compile(r"audit|inspection of records|right to inspect"), ClauseType.AUDIT_RIGHTS),
    (re.compile(r"insurance"), ClauseType.INSURANCE),
    (re.compile(r"force majeure|acts of god"), ClauseType.FORCE_MAJEURE),
    (re.compile(r"non[- ]?solicit|no[- ]?solicit"), ClauseType.NON_SOLICIT),
    (re.compile(r"non[- ]?compet|competitive restriction"), ClauseType.NON_COMPETE),
    (re.compile(r"exclusiv"), ClauseType.EXCLUSIVITY),
    (re.compile(r"right of first (refusal|offer|negotiation)|rofr|rofo|rofn"), ClauseType.ROFR),
    (re.compile(r"most favored nation|price parity"), ClauseType.PAYMENT),
    (re.compile(r"revenue shar|profit shar|royalt"), ClauseType.REVENUE_SHARING),
    (re.compile(r"minimum (commitment|purchase|quota)|minimum development"),
     ClauseType.MINIMUM_COMMITMENT),
    (re.compile(r"assign|transfer|change of control|successors"), ClauseType.ASSIGNMENT),
    (re.compile(r"intellectual property|ip ownership|ownership of|work product|inventions"),
     ClauseType.IP_OWNERSHIP),
    # 'grant of franchise', not bare 'franchis': Soupman has headings like "Name of Franchised
    # Business" and "Operation of the Franchised Business" that are operations clauses, not grants.
    (re.compile(r"licen[sc]e|sublicens|grant of (rights|franchise)|rights granted"),
     ClauseType.LICENSE_GRANT),
    (re.compile(r"warrant|representation"), ClauseType.WARRANTY),
    (re.compile(r"terminat|default|expiration"), ClauseType.TERMINATION),
    (re.compile(r"\bterm\b|renewal|duration|initial and extended"), ClauseType.TERM_AND_RENEWAL),
    (re.compile(r"payment|fee|price|pricing|compensation|invoic|tax|financial provisions"
                r"|charges"), ClauseType.PAYMENT),
    (re.compile(r"notice"), ClauseType.NOTICES),
    (re.compile(r"miscellaneous|entire agreement|severab|counterpart|waiver|further assurance"
                r"|third party beneficiar|headings|interpretation"), ClauseType.BOILERPLATE),
]


class ClauseClassifier(Protocol):
    """Tier 2. NOT IMPLEMENTED -- no Gemini key is configured, so an implementation here would
    be untested code. The contract is fixed now so Layer 4 can depend on it:

    Returns (type, confidence in 0..1) or None to leave the clause UNCLASSIFIED. An
    implementation MUST pass the ancestor headings and the clause text, MUST NOT see the whole
    document (the architectural principle: the model reasons over retrieved, structured data),
    and MUST return a type from ClauseType -- never a free string.
    """

    def classify(
        self, text: str, heading: str | None, ancestor_headings: tuple[str, ...]
    ) -> tuple[ClauseType, float] | None: ...

    @property
    def version(self) -> str: ...


def classify_heading(heading: str | None) -> ClauseType | None:
    """Tier 1. None means no rule fired -- distinct from OTHER, which means 'rule fired and
    nothing fits'. Only the LLM or a human may assign OTHER."""
    if not heading:
        return None
    text = heading.lower()
    for pattern, clause_type in _RULES:
        if pattern.search(text):
            return clause_type
    return None


def classify_clauses(
    clauses: list[Clause], *, inherit: bool = True, llm: ClauseClassifier | None = None
) -> list[Clause]:
    """Assign types. Returns new Clause objects -- Clause is frozen on purpose.

    Order: own heading, then (if inherit) the nearest ancestor whose heading classifies, then
    the LLM, else UNCLASSIFIED.

    `inherit` is a parameter rather than a hardcoded choice because inheritance is a genuine
    trade-off: it lifts coverage from ~42% to ~90%, but a carve-out nested under an indemnity
    clause is NOT itself an indemnity. Hence type_inherited_from, which records the ancestor
    the type came from so a consumer can discount it.
    """
    by_id = {c.id: c for c in clauses}
    out: list[Clause] = []

    for clause in clauses:
        own = classify_heading(clause.heading)
        if own is not None:
            out.append(
                clause.model_copy(update={
                    "clause_type": own,
                    "type_source": "rule",
                    "classifier_version": CLASSIFIER_VERSION,
                })
            )
            continue

        inherited: tuple[ClauseType, str] | None = None
        if inherit:
            parent_id = clause.parent_id
            while parent_id is not None and parent_id in by_id:
                ancestor = by_id[parent_id]
                found = classify_heading(ancestor.heading)
                if found is not None:
                    inherited = (found, ancestor.id)
                    break
                parent_id = ancestor.parent_id

        if inherited is not None:
            clause_type, source_id = inherited
            out.append(
                clause.model_copy(update={
                    "clause_type": clause_type,
                    "type_source": "rule",
                    "classifier_version": CLASSIFIER_VERSION,
                    "type_inherited_from": source_id,
                })
            )
            continue

        if llm is not None:
            verdict = llm.classify(clause.text, clause.heading, clause.ancestor_headings)
            if verdict is not None:
                clause_type, confidence = verdict
                out.append(
                    clause.model_copy(update={
                        "clause_type": clause_type,
                        "type_source": "llm",
                        "type_confidence": confidence,
                        "classifier_version": llm.version,
                    })
                )
                continue

        # Left UNCLASSIFIED on purpose. Layer 5 must never read this as absence of a type.
        out.append(clause)

    return out
