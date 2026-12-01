"""Layer 6: turn CUAD's human labels into clause-level relevance judgements.

CUAD labels are character spans in CUAD's own .txt rendering of each contract. ClauseSight
parses the PDF, so offsets do not line up. DECISION: align by TEXT, not offsets. A clause is
relevant to a (contract, category) query if it contains at least ALIGN_MIN of the gold
answer's word trigrams, or if at least ALIGN_MIN of the clause's trigrams fall inside the
answer (handles an answer that spans several short clauses). Text alignment is robust to the
two renderings differing in whitespace, hyphenation and page furniture.

Metadata categories (document name, parties, dates) are excluded: they are properties of the
contract, not clauses, so clause retrieval is the wrong test for them.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ALIGN_MIN = 0.5
METADATA = {"Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date"}

_TOK = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def trigrams(text: str) -> set[tuple[str, ...]]:
    t = tokens(text)
    if len(t) < 3:
        return {tuple(t)} if t else set()
    return {tuple(t[i : i + 3]) for i in range(len(t) - 2)}


@dataclass
class Query:
    doc_id: str
    category: str
    question: str                      # CUAD's own question text
    answers: list[str]
    relevant: set[str] = field(default_factory=set)   # clause ids
    unaligned_answers: int = 0         # answers no clause covered (parser lost the text)


def category_of(qa_id: str) -> str:
    return qa_id.split("__", 1)[1]


def query_text(question: str) -> str:
    """CUAD question -> what a user would type: '"Cap On Liability" ... Details: <desc>'."""
    m = re.search(r'related to "([^"]+)".*?Details:\s*(.*)', question, re.S)
    return f"{m.group(1)}. {m.group(2).strip()}" if m else question


def load_cuad(json_path: str | Path) -> dict[str, dict]:
    data = json.loads(Path(json_path).read_text())["data"]
    return {d["title"]: d["paragraphs"][0] for d in data}


def build_queries(cuad: dict[str, dict], doc_title_to_id: dict[str, str],
                  clauses_by_doc: dict[str, list[tuple[str, str]]]) -> list[Query]:
    """Only categories with at least one gold answer become queries: a 'find X' query on a
    contract that has no X has no correct ranking, so it measures nothing for retrieval.
    (Absence is tested separately, by the risk-flag evaluation.)"""
    queries: list[Query] = []
    for title, para in cuad.items():
        doc_id = doc_title_to_id.get(title)
        if doc_id is None or doc_id not in clauses_by_doc:
            continue
        clause_grams = [(cid, trigrams(txt)) for cid, txt in clauses_by_doc[doc_id]]
        for qa in para["qas"]:
            cat = category_of(qa["id"])
            if cat in METADATA or not qa["answers"]:
                continue
            answers = list(dict.fromkeys(a["text"] for a in qa["answers"]))
            q = Query(doc_id, cat, query_text(qa["question"]), answers)
            for ans in answers:
                ag = trigrams(ans)
                if not ag:
                    continue
                hit = False
                for cid, cg in clause_grams:
                    if not cg:
                        continue
                    inter = len(ag & cg)
                    if inter / len(ag) >= ALIGN_MIN or inter / len(cg) >= ALIGN_MIN:
                        q.relevant.add(cid)
                        hit = True
                if not hit:
                    q.unaligned_answers += 1
            queries.append(q)
    return queries
