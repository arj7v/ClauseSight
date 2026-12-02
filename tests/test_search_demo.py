"""Tests for the demo wiring: search.py and the deterministic citation check in answer.py.

Uses a tiny fake embedder so these run without WordLlama or any network.
"""

from pathlib import Path

import numpy as np
import pytest

from clausesight.answer import check
from clausesight.models.clause import Clause, ClauseType, DocPart
from clausesight.search import ContractSearch

RERANKER = Path(__file__).parent.parent / "results" / "reranker.pkl"


class FakeEmbedder:
    """Bag-of-letters vectors: deterministic, normalised, good enough to rank."""

    def embed(self, texts, norm=True):
        out = []
        for t in texts:
            v = np.zeros(26, dtype=np.float32)
            for ch in t.lower():
                if "a" <= ch <= "z":
                    v[ord(ch) - 97] += 1
            n = np.linalg.norm(v)
            out.append(v / n if norm and n else v)
        return np.vstack(out)


def _clause(i, number, heading, text, ctype=ClauseType.UNCLASSIFIED):
    start = i * 1000
    return Clause(
        id=f"doc|body|{number}", document_id="doc", part=DocPart.BODY, number=number,
        section_path=(number,), ordinal=i, heading=heading, text=text,
        page_start=1, page_end=1, char_start=start, char_end=start + len(text),
        clause_type=ctype, type_source=None if ctype is ClauseType.UNCLASSIFIED else "rule",
    )


@pytest.fixture
def clauses():
    return [
        _clause(0, "1", "Definitions", "In this Agreement the following terms apply."),
        _clause(1, "2", "Governing Law", "This Agreement shall be governed by the laws of New York.",
                ClauseType.GOVERNING_LAW),
        _clause(2, "3", "Termination", "Either party may terminate on thirty days written notice.",
                ClauseType.TERMINATION),
        _clause(3, "4", "Limitation of Liability",
                "In no event shall liability exceed the fees paid in the prior twelve months.",
                ClauseType.LIMITATION_OF_LIABILITY),
    ]


def test_query_type_uses_heading_rules_then_hints(clauses):
    cs = ContractSearch(clauses, FakeEmbedder(), None)
    assert cs.query_type("Governing law?") == "governing_law"          # heading rule
    assert cs.query_type("What law governs this agreement?") == "governing_law"  # query hint
    assert cs.query_type("hello there") is None


@pytest.mark.parametrize("method", ["BM25", "Dense", "Hybrid RRF"])
def test_search_returns_ranked_clauses(clauses, method):
    cs = ContractSearch(clauses, FakeEmbedder(), None)
    hits = cs.search("governed by the laws of New York", method, k=3)
    assert [h.rank for h in hits] == [1, 2, 3]
    assert len({h.clause.id for h in hits}) == 3
    if method == "BM25":
        assert hits[0].clause.number == "2"


@pytest.mark.skipif(not RERANKER.exists(), reason="run scripts/eval_retrieval.py first")
def test_reranker_prefers_type_matched_clause(clauses):
    cs = ContractSearch(clauses, FakeEmbedder(), RERANKER)
    hits = cs.search("Is there a cap on liability?", "Learned reranker", k=4)
    assert hits[0].clause.clause_type is ClauseType.LIMITATION_OF_LIABILITY


def test_empty_contract_is_rejected():
    with pytest.raises(ValueError):
        ContractSearch([], FakeEmbedder(), None)


def test_risks_cite_real_clause_ids(clauses):
    cs = ContractSearch(clauses, FakeEmbedder(), None)
    flags, det = cs.risks()
    ids = {c.id for c in clauses}
    for f in flags:
        assert set(f["citations"]) <= ids


def test_citation_check_separates_valid_and_invalid():
    a = check("Capped at fees [doc|body|4]. Also [doc|body|9].", ["doc|body|4", "doc|body|2"])
    assert a.cited == ["doc|body|4"] and a.invalid == ["doc|body|9"] and not a.supported
    b = check("New York law [doc|body|2, doc|body|4].", ["doc|body|4", "doc|body|2"])
    assert b.cited == ["doc|body|2", "doc|body|4"] and b.supported
    c = check("NOT FOUND IN RETRIEVED CLAUSES", ["x"])
    assert not c.supported


def test_citation_check_keeps_ids_that_contain_commas():
    a = check("See [doc|body|Term-A,-B].", ["doc|body|Term-A,-B"])
    assert a.cited == ["doc|body|Term-A,-B"] and a.supported
