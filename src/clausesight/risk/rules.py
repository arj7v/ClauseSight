"""Layer 5: deterministic provision detection and risk flags.

DECISION: rules, not an LLM, decide whether a provision exists. A flag is a claim a reviewer
acts on; it must be reproducible and must cite the exact clause that triggered it. Every
Detection therefore carries the clause id and the matched text span.

Each detector is (patterns that must match, optional patterns that veto). Layer 1's
clause_type is used as an extra signal where the type is a reliable topic marker.
"""

import re
from dataclasses import dataclass

RULES_VERSION = "risk-rules-0.2.0"


@dataclass(frozen=True)
class Detector:
    category: str                       # CUAD category name it is evaluated against
    include: tuple[re.Pattern[str], ...]
    exclude: tuple[re.Pattern[str], ...] = ()


def _p(*pats: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.I | re.S) for p in pats)


DETECTORS: list[Detector] = [
    Detector("Cap On Liability", _p(
        r"(aggregate|total|maximum|entire|cumulative)\s+liability[^.]{0,200}(shall not|will not|not to|in no event)\s+exceed",
        r"liability[^.]{0,200}(shall|will) (be )?limited to",
        r"in no event shall[^.]{0,200}liab[^.]{0,200}exceed",
        r"(shall|will) not be liable[^.]{0,120}(in excess of|for more than|exceeding)",
        # v0.2 (from TRAIN misses): CUAD counts damage-type exclusions as a cap on liability.
        r"liab[^.]{0,200}(shall|will) (be )?no greater than",
        r"(not|no party|neither party)[^.]{0,40}(be )?liable[^.]{0,200}(consequential|incidental|indirect|special|punitive|lost profits)",
        r"(consequential|incidental|indirect|punitive)[^.]{0,40}damages[^.]{0,120}(waive|shall not|excluded|not be recoverable)",
        r"sole and exclusive (remedy|liability)",
    )),
    Detector("Uncapped Liability", _p(
        r"(limitation|exclusion|cap)s?[^.]{0,120}(shall|will) not apply to[^.]{0,200}(indemnif|breach|gross negligence|wilful|willful|confidential)",
        r"(foregoing|above)\s+limitations?[^.]{0,60}(shall|will) not apply",
        r"unlimited liability",
        # v0.2 (from TRAIN misses): carve-outs written as 'EXCEPT FOR <indemnity/breach>, ... liable'
        r"except (for |in connection with |with respect to )?[^.]{0,250}(indemnif|breach|confidential|gross negligence|willful|wilful)[^.]{0,400}(liab|damages)",
        r"(shall not|nothing in this)[^.]{0,80}limit[^.]{0,120}(indemnif|confidential)",
    )),
    Detector("Liquidated Damages", _p(r"liquidated damages", r"as a penalty")),
    Detector("Non-Compete", _p(
        r"non[- ]?compet",
        r"(shall|will) not[^.]{0,80}(directly or indirectly)?[^.]{0,60}(compete|engage in[^.]{0,60}(competitive|competing|similar) business|competing product)",
        r"refrain from[^.]{0,80}compet",
    )),
    Detector("Exclusivity", _p(
        r"(?<!non-)(?<!non )\bexclusive (distributor|right|license|licen[cs]ee|supplier|basis|provider|agent|reseller|partner|manufacturer|territory)",
        r"(?<!non-)\bexclusively\b",
        r"shall not[^.]{0,60}(appoint|engage|authori[sz]e) any other (distributor|supplier|agent|reseller)",
    ), _p(r"sole and exclusive remedy")),
    Detector("Anti-Assignment", _p(
        r"(may|shall|will|can) not[^.]{0,40}assign",
        r"assign[^.]{0,200}without (the )?(prior )?(express )?written consent",
        r"no (party|assignment)[^.]{0,80}(assign|without)[^.]{0,80}consent",
    )),
    Detector("Change Of Control", _p(
        r"change (of|in) (the )?control",
        r"(merger|consolidation|acquisition)[^.]{0,120}(deemed|constitute)[^.]{0,40}assignment",
        r"(sale|transfer) of (all or )?substantially all",
    )),
    Detector("Audit Rights", _p(
        r"\baudit",
        r"(inspect|examine)[^.]{0,60}(books|records|accounts)",
    )),
    Detector("Insurance", _p(
        r"(maintain|carry|obtain|procure)[^.]{0,120}insurance",
        r"insurance[^.]{0,80}(coverage|policy|policies|limits)",
    )),
    Detector("Termination For Convenience", _p(
        r"terminat[^.]{0,120}(for any reason|for no reason|without cause|for convenience|in its sole discretion)",
        r"terminat[^.]{0,60}at any time[^.]{0,80}(upon|by giving|with)[^.]{0,40}(notice|days)",
    )),
    Detector("Most Favored Nation", _p(
        r"most favou?red",
        r"(no less|not less|at least as) favou?rable",
        r"(lowest|best) price[^.]{0,60}(offered|charged|granted)",
    )),
    Detector("Rofr/Rofo/Rofn", _p(r"right of first (refusal|offer|negotiation)", r"\brof[rno]\b")),
    Detector("No-Solicit Of Employees", _p(
        r"(solicit|hire|employ|recruit)[^.]{0,120}(employees?|personnel|staff)",
    )),
    Detector("Source Code Escrow", _p(r"(source code)[^.]{0,120}escrow", r"escrow agent")),
    Detector("Covenant Not To Sue", _p(
        r"(not|never)[^.]{0,40}(sue|bring (any )?(action|claim|suit))",
        r"(shall|will) not[^.]{0,40}(contest|challenge)[^.]{0,80}(validity|ownership)",
    )),
    Detector("Governing Law", _p(
        r"(governed by|construed in accordance with|subject to)[^.]{0,120}laws? of",
        r"governing law",
    )),
]

# Which detections become RISK FLAGS for the reviewer, and on which side.
# 'absent' = flag when NOT found (e.g. no cap on liability is itself the risk).
RISK_FLAGS = {
    "MISSING_LIABILITY_CAP": ("Cap On Liability", "absent", "high"),
    "UNCAPPED_LIABILITY_CARVE_OUT": ("Uncapped Liability", "present", "high"),
    "LIQUIDATED_DAMAGES": ("Liquidated Damages", "present", "medium"),
    "NON_COMPETE": ("Non-Compete", "present", "high"),
    "EXCLUSIVITY": ("Exclusivity", "present", "medium"),
    "CHANGE_OF_CONTROL_TRIGGER": ("Change Of Control", "present", "medium"),
    "TERMINATION_FOR_CONVENIENCE": ("Termination For Convenience", "present", "medium"),
    "MISSING_GOVERNING_LAW": ("Governing Law", "absent", "medium"),
    "MFN_PRICING_OBLIGATION": ("Most Favored Nation", "present", "medium"),
    "COVENANT_NOT_TO_SUE": ("Covenant Not To Sue", "present", "low"),
}


@dataclass(frozen=True)
class Detection:
    category: str
    clause_id: str
    matched_text: str            # the exact span that fired -- the citation


def detect(clauses: list[tuple[str, str]]) -> dict[str, list[Detection]]:
    """clauses: (clause_id, text) in document order. Returns category -> detections."""
    out: dict[str, list[Detection]] = {}
    for det in DETECTORS:
        hits = []
        for cid, text in clauses:
            if any(x.search(text) for x in det.exclude) and not any(
                p.search(x.sub("", text)) for p in det.include for x in det.exclude
            ):
                continue
            for p in det.include:
                m = p.search(text)
                if m:
                    hits.append(Detection(det.category, cid, m.group(0)[:300]))
                    break
        if hits:
            out[det.category] = hits
    return out


def risk_flags(detections: dict[str, list[Detection]]) -> list[dict]:
    flags = []
    for name, (cat, mode, severity) in RISK_FLAGS.items():
        found = cat in detections
        if (mode == "present" and found) or (mode == "absent" and not found):
            flags.append({
                "flag": name, "severity": severity, "basis": cat, "mode": mode,
                "citations": [d.clause_id for d in detections.get(cat, [])][:5],
                "rules_version": RULES_VERSION,
            })
    return flags
