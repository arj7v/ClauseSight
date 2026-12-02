"""Answer-quality evaluation of the RAG pipeline (retrieve -> grounded answer), against CUAD.

    python scripts/eval_rag.py data/clausesight.db data/raw/CUAD_v1/CUAD_v1.json

Questions (fixed seed, TEST-split contracts only -- the reranker never trained on them):
  - answerable:   a CUAD category the experts highlighted in that contract. Gold = the clauses
                  aligned to their highlights (the same trigram alignment as the retrieval eval).
  - unanswerable: a CUAD category the experts marked ABSENT in that contract. The right answer
                  is to abstain ("not found"), not to produce something plausible.

Pipeline under test: the deployed single-shot path -- learned-reranker top-k, then
clausesight.answer.answer() with ONE pinned model and no fallback (a score from a silent mix of
models is not reproducible). Every metric is a deterministic comparison with CUAD's labels; no
model grades another model.

Failures are attributed to a layer: if no gold clause was retrieved, abstaining is the correct
behaviour and the miss belongs to retrieval, not to generation.
"""

import argparse
import json
import os
import random
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dotenv import load_dotenv
from eval_retrieval import split_of

from clausesight.answer import OllamaClient, answer
from clausesight.evaluation.gold import (
    METADATA,
    build_queries,
    category_of,
    load_cuad,
    query_text,
)
from clausesight.models.clause import Clause
from clausesight.search import ContractSearch

ANSWERED = ("supported", "partial")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("cuad_json")
    ap.add_argument("--answerable", type=int, default=20)
    ap.add_argument("--unanswerable", type=int, default=10)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=["ollama", "gemini"], default="ollama",
                    help="ollama: local, free, no quota, weights pinned by digest (default)")
    ap.add_argument("--model", default=None, help="default: qwen3.5:9b (ollama) / gemini-3.1-flash-lite (gemini)")
    ap.add_argument("--pause", type=float, default=None, help="seconds between calls; default 0 local, 12 gemini")
    ap.add_argument("--out", default="results/rag_eval.json")
    args = ap.parse_args()
    load_dotenv(".env")
    if args.backend == "ollama":
        client, args.model = OllamaClient(), args.model or "qwen3.5:9b"
        weights = client.digest(args.model)
        key, pause = None, args.pause if args.pause is not None else 0.0
    else:
        client, args.model, weights = None, args.model or "gemini-3.1-flash-lite", "hosted (no digest)"
        key, pause = os.environ["GEMINI_API_KEY"], args.pause if args.pause is not None else 12.0

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    title_to_id = {Path(r["source_filename"]).stem: r["id"] for r in conn.execute("SELECT id, source_filename FROM documents")}
    clauses = defaultdict(list)
    for r in conn.execute("SELECT document_id, clause_json FROM clauses ORDER BY document_id, ordinal"):
        clauses[r["document_id"]].append(Clause.model_validate_json(r["clause_json"]))
    cuad = load_cuad(args.cuad_json)

    # ---- the question set (deterministic for a given seed) ------------------------------
    test_docs = {d for d in clauses if split_of(d) == "test"}
    answerable = [q for q in build_queries(cuad, title_to_id, {d: [(c.id, c.text) for c in clauses[d]] for d in test_docs})
                  if q.relevant]
    unanswerable = []
    for title, para in cuad.items():
        d = title_to_id.get(title)
        if d in test_docs:
            for qa in para["qas"]:
                cat = category_of(qa["id"])
                if cat not in METADATA and not qa["answers"]:
                    unanswerable.append((d, cat, query_text(qa["question"])))
    rng = random.Random(args.seed)
    picked = [("answerable", q.doc_id, q.category, q.question, sorted(q.relevant))
              for q in rng.sample(sorted(answerable, key=lambda q: (q.doc_id, q.category)), args.answerable)]
    picked += [("unanswerable", d, cat, text, [])
               for d, cat, text in rng.sample(sorted(unanswerable), args.unanswerable)]

    # ---- run (cached per question, so a quota error can resume without re-spending calls) --
    cache_path = Path(args.out).with_suffix(".cache.jsonl")
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            r = json.loads(line)
            cache[(r["model"], r["k"], r["doc_id"], r["category"])] = r
    from wordllama import WordLlama
    wl = WordLlama.load()
    searchers: dict[str, ContractSearch] = {}
    records = []
    for i, (kind, d, cat, question, gold) in enumerate(picked, 1):
        ck = (args.model, args.k, d, cat)
        if ck in cache and cache[ck]["status"] != "error":
            records.append(cache[ck])
            continue
        if d not in searchers:
            searchers[d] = ContractSearch(clauses[d], wl, "results/reranker.pkl")
        hits = searchers[d].search(question, k=args.k)
        a = answer(question, hits, client=client, model=args.model, fallbacks=(), key=key)
        rec = {"kind": kind, "doc_id": d, "category": cat, "question": question, "gold": gold,
               "retrieved": [h.clause.id for h in hits], "status": a.status, "cited": a.cited,
               "invalid": list(a.invalid), "uncited": a.uncited, "answer": a.text, "model": args.model,
               "k": args.k, "latency_s": round(a.latency_s, 2), "error": a.error}
        records.append(rec)
        with cache_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{i:2}/{len(picked)}] {kind:12} {cat[:28]:28} -> {a.status}", flush=True)
        time.sleep(pause)

    # ---- metrics -----------------------------------------------------------------------
    ans = [r for r in records if r["kind"] == "answerable"]
    una = [r for r in records if r["kind"] == "unanswerable"]
    rate = lambda xs, f: round(sum(1 for x in xs if f(x)) / len(xs), 4) if xs else None
    retrieved_gold = lambda r: bool(set(r["gold"]) & set(r["retrieved"]))
    cited_gold = lambda r: r["status"] in ANSWERED and bool(set(r["gold"]) & set(r["cited"]))
    all_cited = [c for r in ans for c in r["cited"]]
    summary = {
        "answerable": {
            "n": len(ans),
            "retrieval_hit_at_k": rate(ans, retrieved_gold),
            "answered": rate(ans, lambda r: r["status"] in ANSWERED),
            "fully_supported": rate(ans, lambda r: r["status"] == "supported"),
            "correct_and_cites_gold": rate(ans, cited_gold),
            "citation_precision_vs_gold": round(sum(1 for r in ans for c in r["cited"] if c in r["gold"]) / len(all_cited), 4) if all_cited else None,
            "citation_validity": rate([r for r in ans if r["status"] in ANSWERED], lambda r: not r["invalid"]),
            "abstained_although_gold_retrieved": rate(ans, lambda r: r["status"] == "not_found" and retrieved_gold(r)),
            "abstained_because_retrieval_missed": rate(ans, lambda r: r["status"] == "not_found" and not retrieved_gold(r)),
        },
        "unanswerable": {
            "n": len(una),
            "correct_abstention": rate(una, lambda r: r["status"] == "not_found"),
            "answered_anyway": rate(una, lambda r: r["status"] in ANSWERED),
        },
        "errors": sum(1 for r in records if r["status"] == "error"),
    }
    # Small samples: report a 95% Wilson interval next to each headline rate.
    def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
        if not n:
            return None
        p_, d = k / n, 1 + z * z / n
        c, m = (p_ + z * z / (2 * n)) / d, z * ((p_ * (1 - p_) / n + z * z / (4 * n * n)) ** 0.5) / d
        return [round(c - m, 3), round(c + m, 3)]
    summary["answerable"]["correct_and_cites_gold_ci95"] = wilson(sum(1 for r in ans if cited_gold(r)), len(ans))
    summary["unanswerable"]["correct_abstention_ci95"] = wilson(sum(1 for r in una if r["status"] == "not_found"), len(una))
    report = {"pipeline": f"learned-reranker top-{args.k} -> grounded answer (structured output, enum-constrained citations)",
              "backend": args.backend, "model": args.model, "weights_digest": weights,
              "fallbacks": "none (pinned)", "decoding": "temperature 0, seed 0", "k": args.k,
              "seed": args.seed, "split": "test", "date": datetime.now(UTC).date().isoformat(),
              "summary": summary, "questions": records}
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
