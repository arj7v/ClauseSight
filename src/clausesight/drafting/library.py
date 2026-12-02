"""Standard clause templates and deterministic suggestions.

A small, hand-curated seed of the Phase 3 standards corpus. Each template is ordinary
commercial drafting with bracketed blanks ([●]) for the values a reviewer must choose.
It is template language for discussion, not legal advice.

Suggestions are decided by code, never by a model, and each carries the evidence behind it:
  - "risk flag": a Layer 5 rule fired, e.g. no liability cap was found anywhere.
  - "type not found": no clause was classified as that type by the Layer 1 heading rules.
    This is weaker evidence: the rules classify only part of a contract's clauses, so the
    provision may exist under a heading the rules do not recognise.
"""

from dataclasses import dataclass

from clausesight.labels import type_label
from clausesight.models.clause import ClauseType


@dataclass(frozen=True)
class Template:
    key: str
    clause_type: ClauseType
    heading: str
    text: str


@dataclass(frozen=True)
class Suggestion:
    template: Template
    evidence: str          # "risk flag" | "type not found"
    reason: str


LIBRARY: tuple[Template, ...] = (
    Template("limitation_of_liability", ClauseType.LIMITATION_OF_LIABILITY, "Limitation of Liability",
             "Except for liability arising from a Party's gross negligence, wilful misconduct, breach of "
             "its confidentiality obligations or its indemnification obligations, in no event shall either "
             "Party's aggregate liability arising out of or relating to this Agreement exceed the total "
             "amounts paid or payable by [●] under this Agreement in the [twelve (12)] months immediately "
             "preceding the event giving rise to the claim. In no event shall either Party be liable for "
             "any indirect, incidental, special, consequential or punitive damages, or for any loss of "
             "profits, revenue or data, however caused, even if advised of the possibility of such damages."),
    Template("governing_law", ClauseType.GOVERNING_LAW, "Governing Law",
             "This Agreement and any dispute arising out of or in connection with it shall be governed by "
             "and construed in accordance with the laws of [●], without regard to its conflict of laws "
             "principles."),
    Template("dispute_resolution", ClauseType.DISPUTE_RESOLUTION, "Dispute Resolution",
             "The Parties shall first attempt in good faith to resolve any dispute arising out of or in "
             "connection with this Agreement through negotiation between senior representatives within "
             "[thirty (30)] days of written notice of the dispute. Any dispute not so resolved shall be "
             "referred to and finally resolved by arbitration in [●] under the rules of [●], by a sole "
             "arbitrator. The language of the arbitration shall be English."),
    Template("confidentiality", ClauseType.CONFIDENTIALITY, "Confidentiality",
             "Each Party shall hold in confidence all non-public information disclosed by the other Party "
             "that is marked or reasonably understood to be confidential (“Confidential Information”), "
             "shall use it only to perform its obligations under this Agreement, and shall disclose it only "
             "to its employees and advisers who need to know it and are bound by obligations of "
             "confidentiality no less protective than these. These obligations do not apply to information "
             "that is or becomes public through no fault of the receiving Party, was lawfully known to it "
             "before disclosure, or is required to be disclosed by law, provided that the receiving Party "
             "gives prompt notice where lawful. These obligations survive for [three (3)] years after "
             "termination of this Agreement."),
    Template("termination", ClauseType.TERMINATION, "Termination for Breach",
             "Either Party may terminate this Agreement by written notice if the other Party commits a "
             "material breach of this Agreement and fails to cure that breach within [thirty (30)] days of "
             "receiving written notice describing it, or if the other Party becomes insolvent, makes a "
             "general assignment for the benefit of creditors, or has a receiver appointed over all or "
             "substantially all of its assets."),
    Template("force_majeure", ClauseType.FORCE_MAJEURE, "Force Majeure",
             "Neither Party shall be liable for any failure or delay in performing its obligations (other "
             "than payment obligations) to the extent caused by events beyond its reasonable control, "
             "including acts of God, fire, flood, epidemic, war, terrorism, civil unrest, governmental "
             "action or failure of public utilities. The affected Party shall promptly notify the other "
             "Party and use reasonable efforts to resume performance. If such an event continues for more "
             "than [ninety (90)] days, either Party may terminate this Agreement by written notice."),
    Template("notices", ClauseType.NOTICES, "Notices",
             "All notices under this Agreement shall be in writing and delivered by hand, by internationally "
             "recognised courier or by email with confirmation of transmission, to the address of the "
             "receiving Party set out above or to such other address as a Party may designate by notice. "
             "A notice is effective on receipt."),
    Template("assignment", ClauseType.ASSIGNMENT, "Assignment",
             "Neither Party may assign or transfer this Agreement, in whole or in part, without the prior "
             "written consent of the other Party, which shall not be unreasonably withheld, except that "
             "either Party may assign this Agreement without consent to a successor to all or substantially "
             "all of its business or assets to which this Agreement relates. Any purported assignment in "
             "breach of this Section is void."),
    Template("indemnification", ClauseType.INDEMNIFICATION, "Indemnification",
             "Each Party shall indemnify, defend and hold harmless the other Party and its officers, "
             "directors and employees from and against all third-party claims, losses, damages and "
             "reasonable expenses (including reasonable legal fees) arising out of the indemnifying Party's "
             "breach of this Agreement, negligence or wilful misconduct, provided that the indemnified Party "
             "gives prompt written notice of the claim, allows the indemnifying Party to control its defence "
             "and settlement, and provides reasonable cooperation."),
    Template("insurance", ClauseType.INSURANCE, "Insurance",
             "During the term of this Agreement each Party shall maintain, with reputable insurers, "
             "commercial general liability insurance with limits of not less than [●] per occurrence, and "
             "such other insurance as is customary for its business, and shall provide certificates of "
             "insurance on request."),
    Template("warranty", ClauseType.WARRANTY, "Representations and Warranties",
             "Each Party represents and warrants that it is duly organised and in good standing, that it has "
             "full power and authority to enter into and perform this Agreement, and that its performance "
             "of this Agreement will not breach any agreement to which it is a party. Except as expressly "
             "set out in this Agreement, neither Party makes any other warranty, express or implied."),
    Template("ip_ownership", ClauseType.IP_OWNERSHIP, "Intellectual Property",
             "Each Party retains all right, title and interest in its intellectual property existing before "
             "the Effective Date or developed independently of this Agreement. Nothing in this Agreement "
             "transfers ownership of any intellectual property except as expressly stated."),
    Template("audit_rights", ClauseType.AUDIT_RIGHTS, "Records and Audit",
             "Each Party shall keep complete and accurate records relating to its obligations under this "
             "Agreement for [three (3)] years after the period to which they relate. On [thirty (30)] days' "
             "written notice and not more than once in any twelve-month period, the other Party may audit "
             "those records during normal business hours, at its own expense."),
    Template("term_and_renewal", ClauseType.TERM_AND_RENEWAL, "Term and Renewal",
             "This Agreement commences on the Effective Date and continues for an initial term of [●] "
             "years. It shall renew automatically for successive [one (1)] year terms unless either Party "
             "gives written notice of non-renewal at least [ninety (90)] days before the end of the "
             "then-current term."),
    Template("entire_agreement", ClauseType.BOILERPLATE, "Entire Agreement; Amendment; Severability",
             "This Agreement constitutes the entire agreement between the Parties concerning its subject "
             "matter and supersedes all prior agreements and understandings. No amendment is effective "
             "unless in writing and signed by both Parties. If any provision is held invalid or "
             "unenforceable, the remaining provisions shall continue in full force and effect."),
)

BY_KEY = {t.key: t for t in LIBRARY}

# Risk flag -> template that addresses it. Only flags with a clear remedy are mapped.
FLAG_REMEDY = {
    "MISSING_LIABILITY_CAP": "limitation_of_liability",
    "MISSING_GOVERNING_LAW": "governing_law",
}


def suggest(clauses: list, flags: list[dict]) -> list[Suggestion]:
    """Deterministic: same clauses and flags always give the same suggestions, in the same order.
    `clauses` is the working contract (or parsed clauses): anything with `clause_type`, and
    optionally `template`, set on clauses the user added. An added template is never suggested again."""
    out: list[Suggestion] = []
    seen: set[str] = {k for c in clauses if (k := getattr(c, "template", None))}   # already added
    for f in flags:
        key = FLAG_REMEDY.get(f["flag"])
        if key and key not in seen:
            seen.add(key)
            out.append(Suggestion(BY_KEY[key], "risk flag",
                                  f"Risk flag {f['flag']} fired: no {f['basis'].lower()} clause was detected."))
    present = {c.clause_type for c in clauses}
    for t in LIBRARY:
        if t.key not in seen and t.clause_type not in present:
            seen.add(t.key)
            out.append(Suggestion(t, "type not found",
                                  f"No clause was classified as {type_label(t.clause_type.value)} by the heading rules. "
                                  "Check the contract first: the rules do not classify every clause."))
    return out
