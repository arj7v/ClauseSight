"""Layer 6: evaluate Layer 5 provision detection against CUAD contract-level labels.

Ground truth: CUAD marks a category present in a contract iff its lawyers highlighted >=1 span.
Two questions per category:
  1. Detection -- does the contract contain it? (precision / recall / F1, contract level)
  2. Citation  -- when we say 'present', is the clause we cite one the lawyers highlighted?
Rules were written looking at TRAIN contracts only; TEST numbers are the ones to quote.
"""

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_retrieval import split_of  # noqa: E402

from clausesight.evaluation.gold import build_queries, load_cuad  # noqa: E402
from clausesight.risk.rules import DETECTORS, RISK_FLAGS, detect, risk_flags  # noqa: E402


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def main(db_path: str, cuad_json: str, out_dir: str = "results") -> None:
    conn = sqlite3.connect(db_path)
    title_to_id = {Path(f).stem: i for i, f in conn.execute("SELECT id, source_filename FROM documents")}
    by_doc = defaultdict(list)
    for d, cid, t in conn.execute("SELECT document_id, id, text FROM clauses ORDER BY document_id, ordinal"):
        by_doc[d].append((cid, t))
    cuad = load_cuad(cuad_json)
    gold_present = defaultdict(set)              # doc -> categories present
    gold_clauses = {}                            # (doc, cat) -> relevant clause ids
    for q in build_queries(cuad, title_to_id, by_doc):
        gold_present[q.doc_id].add(q.category)
        gold_clauses[(q.doc_id, q.category)] = q.relevant
    docs = [d for d in by_doc if any(title_to_id.get(t) == d for t in cuad)]

    results = {}
    flag_examples = []
    for split in ("train", "test"):
        ds = [d for d in docs if split_of(d) == split]
        rows = {}
        for det in DETECTORS:
            cat = det.category
            tp = fp = fn = tn = 0
            cite_ok = cite_n = 0
            for d in ds:
                found = detect(by_doc[d]).get(cat, [])
                truth = cat in gold_present[d]
                if found and truth:
                    tp += 1
                    rel = gold_clauses.get((d, cat), set())
                    cite_n += 1
                    cite_ok += int(found[0].clause_id in rel)
                elif found:
                    fp += 1
                elif truth:
                    fn += 1
                else:
                    tn += 1
            p, r, f = prf(tp, fp, fn)
            rows[cat] = {"prevalence": round((tp + fn) / len(ds), 3), "precision": p,
                         "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                         "citation_accuracy": round(cite_ok / cite_n, 4) if cite_n else None}
        tot = [sum(v[k] for v in rows.values()) for k in ("tp", "fp", "fn")]
        cites = [(v["citation_accuracy"], v["tp"]) for v in rows.values() if v["citation_accuracy"] is not None]
        results[split] = {
            "contracts": len(ds), "per_category": rows,
            "micro": dict(zip(("precision", "recall", "f1"), prf(*tot))),
            "macro_f1": round(sum(v["f1"] for v in rows.values()) / len(rows), 4),
            "citation_accuracy_weighted": round(sum(a * n for a, n in cites) / sum(n for _, n in cites), 4),
        }
    # one worked example for the report: flags on a test contract
    ex = next(d for d in docs if split_of(d) == "test" and len(by_doc[d]) > 40)
    flag_examples = {"document_id": ex, "flags": risk_flags(detect(by_doc[ex]))}

    report = {"rules": len(DETECTORS), "risk_flag_types": len(RISK_FLAGS), **results,
              "example_flags": flag_examples}
    Path(out_dir).mkdir(exist_ok=True)
    Path(out_dir, "risk_eval.json").write_text(json.dumps(report, indent=2))
    for split in ("train", "test"):
        r = results[split]
        print(split, r["contracts"], "micro", r["micro"], "macroF1", r["macro_f1"], "cite", r["citation_accuracy_weighted"])
    for c, v in results["test"]["per_category"].items():
        print(f"{c:32s} prev={v['prevalence']:.2f} P={v['precision']:.2f} R={v['recall']:.2f} F1={v['f1']:.2f} cite={v['citation_accuracy']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
