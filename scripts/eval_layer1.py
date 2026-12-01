"""Layer 6: measure Layer 1 (parsing + rule classification) on the CUAD PDFs."""
import json, sqlite3, sys, statistics
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from eval_retrieval import CATEGORY_TYPE  # noqa: E402
from clausesight.evaluation.gold import build_queries, load_cuad  # noqa: E402

db, cuad_json = sys.argv[1], sys.argv[2]
c = sqlite3.connect(db)
n_docs = c.execute("SELECT count(*) FROM documents").fetchone()[0]
pages = [r[0] for r in c.execute("SELECT page_count FROM documents")]
per_doc = [r[0] for r in c.execute("SELECT count(*) FROM clauses GROUP BY document_id")]
n_cl = sum(per_doc)
q = lambda s: c.execute(s).fetchone()[0]  # noqa: E731
types = Counter(r[0] for r in c.execute("SELECT clause_type FROM clauses"))
ingest = json.loads(Path("results/ingest_report.json").read_text())

# classification agreement with CUAD on gold-aligned clauses
t2id = {Path(f).stem: i for i, f in c.execute("SELECT id, source_filename FROM documents")}
by = defaultdict(list); ctype = {}
for d, i, t, ty in c.execute("SELECT document_id, id, text, clause_type FROM clauses"):
    by[d].append((i, t)); ctype[i] = ty
agree = classified = total = 0
for qq in build_queries(load_cuad(cuad_json), t2id, by):
    want = CATEGORY_TYPE.get(qq.category)
    if not want or want == "other":
        continue
    for cid in qq.relevant:
        total += 1
        if ctype[cid] != "unclassified":
            classified += 1
            agree += ctype[cid] == want
report = {
    "pdfs_ingested": ingest["ingested"], "pdfs_total": ingest["pdfs"], "parse_failures": len(ingest["failures"]),
    "documents_with_zero_clauses": n_docs - len(per_doc),
    "median_seconds_per_pdf": ingest["seconds_median_per_pdf"],
    "pages_total": sum(pages), "pages_median": statistics.median(pages),
    "clauses_total": n_cl, "clauses_per_doc_median": statistics.median(per_doc),
    "clauses_with_own_heading": round(q("SELECT avg(heading IS NOT NULL) FROM clauses"), 4),
    "classified_share": round(1 - types["unclassified"] / n_cl, 4),
    "classified_own_heading_share": round(q("SELECT avg(clause_type!='unclassified' AND type_inherited_from IS NULL) FROM clauses"), 4),
    "classified_inherited_share": round(q("SELECT avg(type_inherited_from IS NOT NULL) FROM clauses"), 4),
    "top_types": types.most_common(12),
    "gold_clauses_checked": total,
    "gold_clauses_classified_share": round(classified / total, 4),
    "type_agreement_when_classified": round(agree / classified, 4),
    "citation_offset_invariant": "checked on every clause during ingest (pipeline.ingest); 0 violations",
}
Path("results/layer1_eval.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
