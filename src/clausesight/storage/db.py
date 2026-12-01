"""SQL storage: the structured store Layers 4-6 query.

DECISION: SQLite, with clause_type and section metadata as real columns, not a JSON blob.
The agent's query_clauses tool and the eval aggregations are SQL filters and GROUP BYs over
these columns; a blob would force every query back into Python.
The full Clause is also kept as JSON (clause_json) so a row can be rehydrated losslessly.
"""

import sqlite3
from pathlib import Path

from clausesight.models.clause import Clause, Document

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id              TEXT PRIMARY KEY,
    source_filename TEXT NOT NULL,
    source_sha256   TEXT NOT NULL,
    page_count      INTEGER NOT NULL,
    parser_version  TEXT NOT NULL,
    full_text       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS clauses (
    id                  TEXT PRIMARY KEY,
    document_id         TEXT NOT NULL REFERENCES documents(id),
    ordinal             INTEGER NOT NULL,
    part                TEXT NOT NULL,
    number              TEXT,
    path_str            TEXT NOT NULL,
    depth               INTEGER NOT NULL,
    parent_id           TEXT,
    heading             TEXT,
    ancestor_headings   TEXT NOT NULL,     -- ' > ' joined
    clause_type         TEXT NOT NULL,
    type_source         TEXT,
    type_inherited_from TEXT,
    page_start          INTEGER NOT NULL,
    page_end            INTEGER NOT NULL,
    char_start          INTEGER NOT NULL,
    char_end            INTEGER NOT NULL,
    text                TEXT NOT NULL,
    clause_json         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_clauses_doc  ON clauses(document_id, ordinal);
CREATE INDEX IF NOT EXISTS ix_clauses_type ON clauses(clause_type);
"""


def connect(db_path: str | Path, reset: bool = False) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if reset and path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def save_document(conn: sqlite3.Connection, doc: Document, clauses: list[Clause]) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?)",
        (doc.id, doc.source_filename, doc.source_sha256, doc.page_count,
         doc.parser_version, doc.full_text),
    )
    conn.executemany(
        "INSERT OR REPLACE INTO clauses VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (c.id, c.document_id, c.ordinal, c.part.value, c.number, c.path_str,
             len(c.section_path), c.parent_id, c.heading, " > ".join(c.ancestor_headings),
             c.clause_type.value, c.type_source, c.type_inherited_from,
             c.page_start, c.page_end, c.char_start, c.char_end, c.text,
             c.model_dump_json())
            for c in clauses
        ],
    )


# The agent-facing query tool. DECISION: parameterised filters, NOT raw SQL from the model.
# Letting an LLM write SQL against the store is an injection surface and an unbounded query
# surface; a fixed set of typed filters is what the agent actually needs.
def query_clauses(
    conn: sqlite3.Connection,
    document_id: str,
    clause_type: str | None = None,
    heading_like: str | None = None,
    limit: int = 50,
) -> list[sqlite3.Row]:
    sql = "SELECT * FROM clauses WHERE document_id = ?"
    args: list = [document_id]
    if clause_type:
        sql += " AND clause_type = ?"
        args.append(clause_type)
    if heading_like:
        sql += " AND (heading LIKE ? OR ancestor_headings LIKE ?)"
        args += [f"%{heading_like}%", f"%{heading_like}%"]
    sql += " ORDER BY ordinal LIMIT ?"
    args.append(limit)
    return conn.execute(sql, args).fetchall()
