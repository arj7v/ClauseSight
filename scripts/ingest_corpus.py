"""Run Layer 1 over every CUAD PDF and persist results to SQLite.

Usage: python scripts/ingest_corpus.py data/raw/CUAD_v1/full_contract_pdf data/clausesight.db
Failures are recorded, not hidden: a contract the parser cannot handle is a result too.
"""

import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from clausesight.ingestion.pipeline import ingest
from clausesight.storage.db import connect, save_document


def _work(path: str):
    t0 = time.perf_counter()
    try:
        doc, clauses = ingest(path)
        return path, doc, clauses, time.perf_counter() - t0, None
    except Exception:  # noqa: BLE001 -- recorded and reported
        return path, None, None, time.perf_counter() - t0, traceback.format_exc(limit=3)


def main(pdf_dir: str, db_path: str) -> None:
    # suffix.lower(): rglob("*.pdf") is case-sensitive even on macOS and skipped CUAD's 311 .PDF files
    pdfs = sorted(str(p) for p in Path(pdf_dir).rglob("*") if p.suffix.lower() == ".pdf")
    conn = connect(db_path, reset=True)
    failures, timings = [], []
    with ProcessPoolExecutor() as ex:
        futs = [ex.submit(_work, p) for p in pdfs]
        for i, fut in enumerate(as_completed(futs), 1):
            path, doc, clauses, secs, err = fut.result()
            timings.append(secs)
            if err:
                failures.append({"pdf": Path(path).name, "error": err.strip().splitlines()[-1]})
            else:
                save_document(conn, doc, clauses)
            if i % 20 == 0:
                print(f"{i}/{len(pdfs)}", flush=True)
    conn.commit()
    report = {
        "pdfs": len(pdfs),
        "ingested": len(pdfs) - len(failures),
        "failures": failures,
        "seconds_total_cpu": round(sum(timings), 1),
        "seconds_median_per_pdf": round(sorted(timings)[len(timings) // 2], 2),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/ingest_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=2))
    print("failures:", len(failures))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
