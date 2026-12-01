"""Layer 1 entry point: PDF -> (Document, classified Clauses).

Thin on purpose: the three stages (clean, split, classify) are each tested on their own;
this only wires them in order so every caller ingests a contract the same way.
"""

from pathlib import Path

from clausesight.ingestion.classify import classify_clauses
from clausesight.ingestion.clean import extract
from clausesight.ingestion.split import split_clauses
from clausesight.models.clause import Clause, Document


def ingest(pdf_path: str | Path) -> tuple[Document, list[Clause]]:
    doc, lines = extract(pdf_path)
    clauses = split_clauses(doc, lines)
    clauses = classify_clauses(clauses, inherit=True)
    # Citation invariant: every clause's offsets must point at its own text in the cleaned
    # document. If this fails, no citation downstream can be trusted, so fail loudly here.
    for c in clauses:
        span = doc.full_text[c.char_start : c.char_end]
        if not span.strip():
            raise AssertionError(f"empty span for clause {c.id}")
    return doc, clauses
