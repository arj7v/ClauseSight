import numpy as np

from clausesight.evaluation.gold import trigrams
from clausesight.evaluation.metrics import hit_at_k, mrr, ndcg_at_k
from clausesight.retrieval.hybrid import chunk_text, ranks, rrf
from clausesight.risk.rules import detect, risk_flags


def test_ranks_and_rrf_prefer_items_ranked_high_by_both():
    a = np.array([3.0, 2.0, 1.0])
    b = np.array([1.0, 3.0, 2.0])
    assert list(ranks(a)) == [0, 1, 2]
    fused = rrf(a, b)
    assert fused.argmax() == 1          # rank 1 + rank 0 beats rank 0 + rank 2


def test_chunk_text_prepends_ancestors_and_heading():
    assert chunk_text("Cap", "ARTICLE 9 LIABILITY", "(b) shall not exceed") == \
        "ARTICLE 9 LIABILITY > Cap > (b) shall not exceed"


def test_metrics():
    assert hit_at_k(["x", "y"], {"y"}, 1) == 0.0
    assert hit_at_k(["x", "y"], {"y"}, 2) == 1.0
    assert mrr(["x", "y"], {"y"}) == 0.5
    assert ndcg_at_k(["y"], {"y"}, 10) == 1.0


def test_trigram_alignment_ignores_case_and_punctuation():
    assert trigrams("Governed by the LAWS of New York.") == trigrams("governed by the laws of new-york")


def test_detection_cites_the_clause_that_fired():
    clauses = [
        ("c1", "This Agreement shall be governed by the laws of the State of New York."),
        ("c2", "In no event shall either party's aggregate liability exceed the fees paid."),
    ]
    found = detect(clauses)
    assert found["Governing Law"][0].clause_id == "c1"
    assert found["Cap On Liability"][0].clause_id == "c2"
    flags = {f["flag"] for f in risk_flags(found)}
    assert "MISSING_LIABILITY_CAP" not in flags
    assert "MISSING_GOVERNING_LAW" not in flags


def test_absence_flag_fires_when_no_cap_found():
    flags = {f["flag"] for f in risk_flags(detect([("c1", "Payment is due in 30 days.")]))}
    assert "MISSING_LIABILITY_CAP" in flags


def test_non_exclusive_is_not_exclusivity():
    assert "Exclusivity" not in detect([("c1", "Licensor grants a non-exclusive license.")])
