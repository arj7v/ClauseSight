"""Single-contract search + risk view: what the demo app calls.

Nothing new is decided here. It wires the tested layers together for ONE contract, using
exactly the feature computation and the trained reranker that scripts/eval_retrieval.py
reports numbers for (results/reranker.pkl is written by that script).

The one piece the eval does not need: a free-text question has no CUAD category, so the
type the question asks about is found by running the Layer 1 heading rules over the
question itself (classify_heading). Same rules, same determinism; None if no rule fires,
in which case type_match is 0 for every clause and the reranker leans on the scores.
"""

import hashlib
import pickle
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clausesight.drafting.working import WorkingClause
from clausesight.ingestion.classify import classify_heading
from clausesight.models.clause import Clause
from clausesight.retrieval.hybrid import (
    bm25_scores,
    build_index,
    chunk_text,
    dense_scores,
    rrf,
)
from clausesight.retrieval.rerank import features
from clausesight.risk.rules import detect, risk_flags

CANDIDATES = 50          # must match scripts/eval_retrieval.py

# Questions are phrased differently from headings ("what law governs" vs "Governing Law"), so a
# few explicit query-side patterns are tried when the heading rules find nothing. Listed here,
# not learned, so the mapping is inspectable. Used only by the demo; the eval uses CUAD categories.
_QUERY_HINTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\blaws?\b.*\bgovern|govern.*\blaws?\b|jurisdiction"), "governing_law"),
    (re.compile(r"terminat|cancel|notice period"), "termination"),
    (re.compile(r"\bliab|damages"), "limitation_of_liability"),
    (re.compile(r"assign|change of control|transfer"), "assignment"),
    (re.compile(r"confidential|disclos"), "confidentiality"),
    (re.compile(r"intellectual property|\bip\b|owns?\b|ownership"), "ip_ownership"),
    (re.compile(r"\bpay|fee|price|royalt"), "payment"),
    (re.compile(r"\bterm\b|renew|expire|duration"), "term_and_renewal"),
]
METHODS = ("BM25", "Dense", "Hybrid RRF", "Learned reranker")


@dataclass(frozen=True)
class Hit:
    rank: int
    clause: Clause | WorkingClause
    score: float


class CachedEmbedder:
    """Wraps an embedder and caches vectors by sha1(text). Re-indexing an edited contract then
    embeds only the clauses whose text is new or changed; everything else is a dictionary hit.
    Exposes `embedded` (texts actually sent to the model) so tests can prove that."""

    def __init__(self, inner):
        self.inner = inner
        self._vecs: dict[str, np.ndarray] = {}
        self.embedded = 0

    def embed(self, texts: Sequence[str], norm: bool = True) -> np.ndarray:
        keys = [hashlib.sha1(f"{norm}|{t}".encode()).hexdigest() for t in texts]
        missing = list(dict.fromkeys(t for t, k in zip(texts, keys, strict=True) if k not in self._vecs))
        if missing:
            vecs = np.asarray(self.inner.embed(missing, norm=norm), dtype=np.float32)
            for t, v in zip(missing, vecs, strict=True):
                self._vecs[hashlib.sha1(f"{norm}|{t}".encode()).hexdigest()] = v
            self.embedded += len(missing)
        return np.stack([self._vecs[k] for k in keys]) if keys else np.zeros((0, 0), dtype=np.float32)


class ContractSearch:
    def __init__(self, clauses: Sequence[Clause | WorkingClause], embedder,
                 reranker_path: str | Path | None):
        if not clauses:
            raise ValueError("no clauses: the parser found no numbered structure in this PDF")
        self.clauses = clauses
        self.embedder = embedder
        texts = [chunk_text(c.heading, " > ".join(c.ancestor_headings), c.text) for c in clauses]
        self.index = build_index([c.id for c in clauses], texts, embedder)
        self.model = None
        if reranker_path and Path(reranker_path).exists():
            with open(reranker_path, "rb") as fh:
                self.model = pickle.load(fh)

    def query_type(self, question: str) -> str | None:
        t = classify_heading(question)
        if t:
            return t.value
        q = question.lower()
        return next((typ for pat, typ in _QUERY_HINTS if pat.search(q)), None)

    def scores(self, question: str) -> dict[str, np.ndarray]:
        cs = self.clauses
        b = bm25_scores(self.index, question)
        q = np.asarray(self.embedder.embed([question], norm=True), dtype=np.float32)[0]
        dn = dense_scores(self.index, q)
        h = rrf(b, dn)
        out = {"BM25": b, "Dense": dn, "Hybrid RRF": h}
        if self.model is not None:
            want = self.query_type(question)
            tm = np.array([float(want is not None and c.clause_type.value == want) for c in cs])
            tm_own = np.array([float(want is not None and c.clause_type.value == want
                                     and c.type_inherited_from is None) for c in cs])
            uncl = np.array([float(c.clause_type.value == "unclassified") for c in cs])
            X = features(b, dn, h, tm, tm_own, uncl,
                         np.array([len(c.text) for c in cs], dtype=np.float32),
                         np.array([len(c.section_path) for c in cs], dtype=np.float32))
            s = np.full(len(cs), -1e9, dtype=np.float64)   # non-candidates stay at the bottom
            cand = np.argsort(-h, kind="stable")[:CANDIDATES]
            s[cand] = self.model.decision_function(X[cand])
            out["Learned reranker"] = s
        return out

    def search(self, question: str, method: str = "Learned reranker", k: int = 5) -> list[Hit]:
        s = self.scores(question)[method]
        order = np.argsort(-s, kind="stable")[:k]
        return [Hit(i + 1, self.clauses[j], float(s[j])) for i, j in enumerate(order)]

    def risks(self) -> tuple[list[dict], dict]:
        det = detect([(c.id, c.text) for c in self.clauses])
        return risk_flags(det), det

    def clause(self, clause_id: str) -> Clause | WorkingClause:
        return next(c for c in self.clauses if c.id == clause_id)
