"""Layer 6: retrieval evaluation on CUAD, held-out by contract.

For every (contract, category) pair where CUAD's lawyers marked at least one span, rank that
contract's clauses for the category question and score against the aligned gold clauses.

Split: contracts are assigned to TRAIN/TEST by a hash of their id (deterministic, ~50/50).
Only the learned reranker uses TRAIN; every number reported is on TEST.
"""

import hashlib
import json
import pickle
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from wordllama import WordLlama

from clausesight.evaluation.gold import build_queries, load_cuad
from clausesight.evaluation.metrics import hit_at_k, mrr, ndcg_at_k, recall_at_k
from clausesight.retrieval.hybrid import (
    bm25_scores, build_index, chunk_text, dense_scores, rrf,
)
from clausesight.retrieval.rerank import features, train

# CUAD category -> the ClauseType Layer 1 should assign (from notebooks/cuad_taxonomy_mapping.md).
CATEGORY_TYPE = {
    "Governing Law": "governing_law", "Non-Compete": "non_compete", "Exclusivity": "exclusivity",
    "Insurance": "insurance", "License Grant": "license_grant",
    "Ip Ownership Assignment": "ip_ownership", "Joint Ip Ownership": "ip_ownership",
    "Anti-Assignment": "assignment", "Change Of Control": "assignment",
    "Termination For Convenience": "termination", "Audit Rights": "audit_rights",
    "Post-Termination Services": "post_termination_services",
    "Revenue/Profit Sharing": "revenue_sharing", "Minimum Commitment": "minimum_commitment",
    "Volume Restriction": "minimum_commitment", "Rofr/Rofo/Rofn": "rofr",
    "No-Solicit Of Employees": "non_solicit", "No-Solicit Of Customers": "non_solicit",
    "Covenant Not To Sue": "dispute_resolution", "Liquidated Damages": "limitation_of_liability",
    "Cap On Liability": "limitation_of_liability", "Uncapped Liability": "limitation_of_liability",
    "Third Party Beneficiary": "boilerplate", "Competitive Restriction Exception": "non_compete",
    "Renewal Term": "term_and_renewal", "Notice Period To Terminate Renewal": "term_and_renewal",
    "Warranty Duration": "warranty", "Most Favored Nation": "payment",
    "Price Restrictions": "payment",
    "Non-Transferable License": "license_grant", "Irrevocable Or Perpetual License": "license_grant",
    "Affiliate License-Licensee": "license_grant", "Affiliate License-Licensor": "license_grant",
    "Unlimited/All-You-Can-Eat-License": "license_grant", "Source Code Escrow": "other",
    "Non-Disparagement": "other",
}
KS = (1, 3, 5, 10)
CANDIDATES = 50


def split_of(doc_id: str) -> str:
    return "test" if int(hashlib.sha1(doc_id.encode()).hexdigest(), 16) % 2 == 0 else "train"


def main(db_path: str, cuad_json: str, out_dir: str = "results") -> None:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    title_to_id = {Path(r["source_filename"]).stem: r["id"]
                   for r in conn.execute("SELECT id, source_filename FROM documents")}
    rows = defaultdict(list)
    for r in conn.execute("SELECT * FROM clauses ORDER BY document_id, ordinal"):
        rows[r["document_id"]].append(r)
    queries = build_queries(load_cuad(cuad_json), title_to_id,
                            {d: [(r["id"], r["text"]) for r in rs] for d, rs in rows.items()})
    queries = [q for q in queries if q.relevant]

    wl = WordLlama.load()
    t0 = time.perf_counter()
    indexes = {}
    for d, rs in rows.items():
        texts = [chunk_text(r["heading"], r["ancestor_headings"], r["text"]) for r in rs]
        indexes[d] = build_index([r["id"] for r in rs], texts, wl)
    index_secs = time.perf_counter() - t0

    q_texts = sorted({q.question for q in queries})
    q_emb = dict(zip(q_texts, np.asarray(wl.embed(q_texts, norm=True), dtype=np.float32)))

    # ---- score every query with every method ------------------------------------------
    per_query = []           # dicts with ranked lists per method + features for reranker
    lat = defaultdict(list)
    for q in queries:
        idx, rs = indexes[q.doc_id], rows[q.doc_id]
        want = CATEGORY_TYPE.get(q.category)
        t = time.perf_counter(); b = bm25_scores(idx, q.question); lat["bm25"].append(time.perf_counter() - t)
        t = time.perf_counter(); dn = dense_scores(idx, q_emb[q.question]); lat["dense"].append(time.perf_counter() - t)
        h = rrf(b, dn)
        tm = np.array([float(want is not None and r["clause_type"] == want) for r in rs])
        tm_own = np.array([float(want is not None and r["clause_type"] == want
                                 and r["type_inherited_from"] is None) for r in rs])
        uncl = np.array([float(r["clause_type"] == "unclassified") for r in rs])
        typed = h + tm * (1.0 / 61)      # heuristic: a type match is worth one top-rank vote
        X = features(b, dn, h, tm, tm_own, uncl,
                     np.array([len(r["text"]) for r in rs], dtype=np.float32),
                     np.array([len(r["path_str"].split(" > ")) for r in rs], dtype=np.float32))
        y = np.array([float(i in q.relevant) for i in idx.ids])
        cand = np.argsort(-h, kind="stable")[:CANDIDATES]
        order = lambda s: [idx.ids[i] for i in np.argsort(-s, kind="stable")]  # noqa: E731
        per_query.append({
            "q": q, "split": split_of(q.doc_id), "cand": cand, "X": X, "y": y, "h": h,
            "ranked": {"BM25": order(b), "Dense (WordLlama)": order(dn),
                       "Hybrid RRF": order(h),
                       "BM25 + type filter": order(rrf(b) + tm * (1.0 / 61)),
                       "Hybrid RRF + type filter": order(typed)},
        })

    # ---- learned reranker: fit on TRAIN candidates, apply to TEST ----------------------
    tr = [p for p in per_query if p["split"] == "train"]
    Xtr = np.vstack([p["X"][p["cand"]] for p in tr])
    ytr = np.concatenate([p["y"][p["cand"]] for p in tr])
    model = train(Xtr, ytr)
    # Saved so the demo app scores with exactly the model whose TEST numbers are reported.
    Path(out_dir).mkdir(exist_ok=True)
    with open(Path(out_dir, "reranker.pkl"), "wb") as fh:
        pickle.dump(model, fh)
    for p in per_query:
        s = p["h"] * 0 - 1e9                       # non-candidates stay at the bottom
        t = time.perf_counter()
        s[p["cand"]] = model.decision_function(p["X"][p["cand"]])
        lat["rerank"].append(time.perf_counter() - t)
        ids = indexes[p["q"].doc_id].ids
        p["ranked"]["Hybrid + learned reranker"] = [ids[i] for i in np.argsort(-s, kind="stable")]

    # ---- metrics on TEST ------------------------------------------------------------
    test = [p for p in per_query if p["split"] == "test"]
    methods = list(test[0]["ranked"])

    def score(ps, m):
        out = {f"Hit@{k}": statistics.mean(hit_at_k(p["ranked"][m], p["q"].relevant, k) for p in ps) for k in KS}
        out["Recall@5"] = statistics.mean(recall_at_k(p["ranked"][m], p["q"].relevant, 5) for p in ps)
        out["MRR"] = statistics.mean(mrr(p["ranked"][m], p["q"].relevant) for p in ps)
        out["nDCG@10"] = statistics.mean(ndcg_at_k(p["ranked"][m], p["q"].relevant, 10) for p in ps)
        return {k: round(v, 4) for k, v in out.items()}

    overall = {m: score(test, m) for m in methods}
    by_cat = defaultdict(list)
    for p in test:
        by_cat[p["q"].category].append(p)
    per_category = {c: {"n": len(ps), **{m: score(ps, m)["Hit@5"] for m in
                                         ("BM25", "Dense (WordLlama)", "Hybrid RRF",
                                          "Hybrid + learned reranker")}}
                    for c, ps in sorted(by_cat.items(), key=lambda kv: -len(kv[1]))}
    coef = dict(zip(
        ["bm25_z", "dense", "dense_z", "rrf", "inv_rank_bm25", "inv_rank_dense", "type_match",
         "type_match_own_heading", "is_unclassified", "log_len", "depth"],
        [round(float(c), 3) for c in model.coef_[0]]))
    n_clauses_test = statistics.mean(len(rows[p["q"].doc_id]) for p in test)

    # Paired bootstrap over test queries: is the reranker's MRR gain over BM25 real?
    rng = np.random.default_rng(0)
    a = np.array([mrr(p["ranked"]["Hybrid + learned reranker"], p["q"].relevant) for p in test])
    b0 = np.array([mrr(p["ranked"]["BM25"], p["q"].relevant) for p in test])
    diffs = [(a[i] - b0[i]).mean() for i in (rng.integers(0, len(test), len(test)) for _ in range(5000))]
    significance = {
        "mrr_gain_reranker_vs_bm25": round(float((a - b0).mean()), 4),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "bootstrap_resamples": 5000,
    }

    report = {
        "dataset": "CUAD v1, all 510 contract PDFs, parsed from PDF by Layer 1",
        "contracts_with_queries": len({p["q"].doc_id for p in per_query}),
        "train_queries": len(tr), "test_queries": len(test),
        "test_contracts": len({p["q"].doc_id for p in test}),
        "mean_clauses_per_test_contract": round(n_clauses_test, 1),
        "random_baseline_hit@5_approx": round(statistics.mean(
            min(1.0, 5 * len(p["q"].relevant) / len(rows[p["q"].doc_id])) for p in test), 4),
        "overall_test": overall,
        "significance": significance,
        "per_category_test_hit@5": per_category,
        "reranker_coefficients": coef,
        "latency_ms_median": {k: round(1000 * statistics.median(v), 3) for k, v in lat.items()},
        "index_build_seconds_all_contracts": round(index_secs, 1),
    }
    Path(out_dir).mkdir(exist_ok=True)
    Path(out_dir, "retrieval_eval.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "per_category_test_hit@5"}, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
