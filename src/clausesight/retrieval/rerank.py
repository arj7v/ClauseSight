"""Layer 3 reranking stage.

Planned: a cross-encoder (bge-reranker). Not used: model weights are served from Hugging
Face, which is unreachable from the build environment, so a cross-encoder result could not
be produced and is NOT reported.

Implemented instead: a LEARNED reranker -- logistic regression over retrieval signals plus
the structural signal Layer 1 provides (does the clause's classified type match the type the
query asks about?). It is trained on contracts in the TRAIN split only and evaluated on
held-out TEST contracts, so its numbers are not fitted to the data they are reported on.

Why this is still worth having: it is how the structured layer earns its keep in retrieval.
A dense model cannot know that a clause sits under 'ARTICLE 12 LIMITATION OF LIABILITY';
the Layer 1 classifier can, and the reranker learns how much to trust that.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from clausesight.retrieval.hybrid import ranks

FEATURES = [
    "bm25_z", "dense", "dense_z", "rrf", "inv_rank_bm25", "inv_rank_dense",
    "type_match", "type_match_own_heading", "is_unclassified", "log_len", "depth",
]


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def features(bm25: np.ndarray, dense: np.ndarray, rrf_s: np.ndarray, type_match: np.ndarray,
             type_own: np.ndarray, unclassified: np.ndarray, lengths: np.ndarray,
             depth: np.ndarray) -> np.ndarray:
    return np.column_stack([
        _z(bm25), dense, _z(dense), rrf_s * 60,
        1.0 / (1 + ranks(bm25)), 1.0 / (1 + ranks(dense)),
        type_match, type_own, unclassified, np.log1p(lengths), depth,
    ]).astype(np.float32)


def train(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    model.fit(X, y)
    return model
