"""Index caching: the fingerprint keys the search index, CachedEmbedder avoids re-embedding."""

import numpy as np

from clausesight.drafting.render import Added, Edits
from clausesight.drafting.working import fingerprint, working_contract
from clausesight.search import CachedEmbedder, ContractSearch
from tests.test_drafting import sample


class CountingEmbedder:
    """Deterministic fake: a vector per text from its hash; counts what it is asked to embed."""

    def __init__(self):
        self.seen: list[str] = []

    def embed(self, texts, norm=True):
        self.seen += list(texts)
        out = []
        for t in texts:
            v = np.random.default_rng(abs(hash(t)) % 2**32).standard_normal(16).astype(np.float32)
            out.append(v / np.linalg.norm(v))
        return np.stack(out)


def test_fingerprint_is_stable_for_the_same_contract():
    cl = sample()
    assert fingerprint(working_contract(cl, Edits())) == fingerprint(working_contract(cl, Edits()))


def test_fingerprint_changes_on_every_kind_of_edit():
    cl = sample()
    base = fingerprint(working_contract(cl, Edits()))
    variants = [Edits(removed={cl[2].id}), Edits(text={cl[2].id: "2. PAYMENT. Sixty days."}),
                Edits(added=[Added("Insurance", "x", "insurance")])]
    keys = [fingerprint(working_contract(cl, e)) for e in variants]
    assert base not in keys and len(set(keys)) == 3


def test_cached_embedder_only_embeds_new_or_changed_text():
    inner = CountingEmbedder()
    emb = CachedEmbedder(inner)
    a = emb.embed(["alpha", "beta"])
    b = emb.embed(["beta", "alpha", "gamma"])
    assert inner.seen == ["alpha", "beta", "gamma"]          # beta and alpha were cache hits
    assert np.allclose(a[0], b[1]) and np.allclose(a[1], b[0])  # same text -> same vector
    assert emb.embedded == 3


def test_reindexing_after_an_addition_embeds_only_the_new_clause():
    cl = sample()
    inner = CountingEmbedder()
    emb = CachedEmbedder(inner)
    ContractSearch(working_contract(cl, Edits()), emb, None)
    first = len(inner.seen)
    ContractSearch(working_contract(cl, Edits(added=[Added("Insurance", "x", "insurance")])), emb, None)
    assert first == len(cl) and len(inner.seen) == first + 1
