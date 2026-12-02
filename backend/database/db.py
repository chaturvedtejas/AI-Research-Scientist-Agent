"""SQLite database initialization and connection management."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS research_runs (
    run_id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    domain TEXT NOT NULL,
    max_papers INTEGER NOT NULL,
    run_experiment INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL,
    current_stage TEXT NOT NULL,
    progress_pct INTEGER NOT NULL DEFAULT 0,
    plan_json TEXT,
    comparison_json TEXT,
    gaps_json TEXT,
    experiment_design_json TEXT,
    experiment_result_json TEXT,
    report_json TEXT,
    stage_logs_json TEXT NOT NULL DEFAULT '[]',
    error_message TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    authors_json TEXT NOT NULL,
    year INTEGER,
    published_date TEXT,
    venue TEXT,
    doi TEXT,
    arxiv_id TEXT,
    source_provider TEXT NOT NULL,
    source_url TEXT NOT NULL,
    pdf_url TEXT,
    abstract TEXT NOT NULL DEFAULT '',
    citation_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES research_runs(run_id) ON DELETE CASCADE,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    citation_key TEXT NOT NULL,
    relevance_score REAL NOT NULL DEFAULT 0.0,
    processed_json TEXT,
    analysis_json TEXT,
    UNIQUE(run_id, paper_id)
);

CREATE TABLE IF NOT EXISTS paper_chunks (
    chunk_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    faiss_id INTEGER NOT NULL,
    section_name TEXT NOT NULL,
    page_number INTEGER,
    content TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_run_papers_run_id ON run_papers(run_id);
CREATE INDEX IF NOT EXISTS idx_paper_chunks_paper_id ON paper_chunks(paper_id);
"""


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path, check_same_thread=False) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()


@contextmanager
def get_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
