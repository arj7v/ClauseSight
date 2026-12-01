"""Layers 2-3: index clauses and retrieve them with BM25, dense, and hybrid fusion.

Index unit = one Clause (from Layer 1), never a fixed-size window. DECISION: the retrieval
chunk is the clause plus its ancestor headings ("ARTICLE 9 INDEMNIFICATION > 9.2 Procedure >
<text>"). A headless sub-clause like "(b) ... shall not exceed the fees paid" is unfindable
by a 'liability cap' query on its own text; its ancestors carry the topic.

Why hybrid: legal text has exact tokens that must match (defined terms, 'Section 7.2',
'Force Majeure') -- BM25's strength -- and paraphrase ('cap on liability' vs 'shall not
exceed the amounts paid') -- the dense model's strength. Reciprocal Rank Fusion combines the
two by RANK, so the incomparable score scales of BM25 and cosine never have to be calibrated.
"""

from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from clausesight.evaluation.gold import tokens

RRF_K = 60  # standard constant from Cormack et al. (2009); dampens the top-rank advantage

_STOP = set(
    "the a an of to and or in on for by with is are be shall this that any as at from its it "
    "such which other under all if not may no".split()
)


def bm25_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in _STOP]


@dataclass
class ClauseIndex:
    """Per-contract index. Retrieval is always scoped to one contract (plus, separately,
    the standards corpus), so per-document indexes keep BM25 IDF statistics local."""

    ids: list[str]
    texts: list[str]
    bm25: BM25Okapi
    emb: np.ndarray            # (n, d), L2-normalised


def chunk_text(heading: str | None, ancestors: str, text: str) -> str:
    parts = [ancestors] if ancestors else []
    if heading:
        parts.append(heading)
    parts.append(text)
    return " > ".join(parts)


def build_index(ids: list[str], texts: list[str], embedder) -> ClauseIndex:
    bm25 = BM25Okapi([bm25_tokens(t) or ["_"] for t in texts])
    emb = np.asarray(embedder.embed(texts, norm=True), dtype=np.float32)
    return ClauseIndex(ids, texts, bm25, emb)


def bm25_scores(index: ClauseIndex, query: str) -> np.ndarray:
    return np.asarray(index.bm25.get_scores(bm25_tokens(query)), dtype=np.float32)


def dense_scores(index: ClauseIndex, q_emb: np.ndarray) -> np.ndarray:
    return index.emb @ q_emb


def ranks(scores: np.ndarray) -> np.ndarray:
    """0-based rank of each item (0 = best). Stable on ties."""
    order = np.argsort(-scores, kind="stable")
    r = np.empty_like(order)
    r[order] = np.arange(len(order))
    return r


def rrf(*score_arrays: np.ndarray, k: int = RRF_K) -> np.ndarray:
    return sum(1.0 / (k + ranks(s) + 1) for s in score_arrays)
