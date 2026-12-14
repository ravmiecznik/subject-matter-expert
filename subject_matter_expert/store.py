"""SQLite-backed chunk store: metadata, FTS5 keyword index, and vectors."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import config

if TYPE_CHECKING:
    from .sources.base import Chunk, Unit

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id             INTEGER PRIMARY KEY,
    text           TEXT NOT NULL,
    title          TEXT NOT NULL,
    number         TEXT,
    part           TEXT,
    chapter        TEXT,
    chapter_number INTEGER,
    document       TEXT,
    loc_start      INTEGER NOT NULL,
    loc_end        INTEGER NOT NULL,
    printed_start  INTEGER,
    printed_end    INTEGER,
    locator        TEXT NOT NULL DEFAULT 'page',
    code_ratio     REAL NOT NULL,
    word_count     INTEGER NOT NULL,
    embedding      BLOB
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    title,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS units (
    id             INTEGER PRIMARY KEY,
    title          TEXT NOT NULL,
    number         TEXT,
    part           TEXT,
    chapter        TEXT,
    chapter_number INTEGER,
    document       TEXT,
    loc_start      INTEGER NOT NULL,
    loc_end        INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_chapter  ON chunks(chapter_number);
CREATE INDEX IF NOT EXISTS idx_chunks_loc      ON chunks(loc_start);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document);
"""

_TOKEN = re.compile(r"[A-Za-z0-9_]+")

# Natural-language questions ("how does X work?") otherwise drag in thousands of
# irrelevant chunks through the OR pass.
_STOPWORDS = frozenset(
    """a an the and or but if then than that this these those of in on at to for from by with
    without into over under is are was were be been being do does did doing have has had having
    can could should would will shall may might must i you he she it we they me my your what
    which who whom when where why how about as not no there here get use used using work works
    example examples explain show tell please""".split()
)

CHUNK_COLUMNS = (
    "id, text, title, number, part, chapter, chapter_number, document, "
    "loc_start, loc_end, printed_start, printed_end, locator, code_ratio, word_count"
)


@dataclass
class Hit:
    """A retrieved chunk with an optional ranking score."""

    id: int
    text: str
    title: str
    number: str | None
    part: str | None
    chapter: str | None
    chapter_number: int | None
    document: str | None
    loc_start: int
    loc_end: int
    printed_start: int | None
    printed_end: int | None
    locator: str
    code_ratio: float
    word_count: int
    score: float = 0.0

    @property
    def section(self) -> str:
        """Section label combining number and title when available."""
        return f"{self.number} {self.title}".strip() if self.number else self.title

    def where(self) -> str:
        """Human-readable position, in whatever unit this source measures in."""
        if self.printed_start is None:
            return f"{self.locator} {self.loc_start + 1}"
        if self.locator == "page":
            if self.printed_end in (None, self.printed_start):
                return f"p. {self.printed_start}"
            return f"pp. {self.printed_start}-{self.printed_end}"
        if self.printed_end in (None, self.printed_start):
            return f"line {self.printed_start}"
        return f"lines {self.printed_start}-{self.printed_end}"

    def citation(self, corpus_title: str = "", multi_document: bool = False) -> str:
        """Build a compact citation string for display or tool output."""
        chapter = f"ch. {self.chapter_number}" if self.chapter_number else (self.chapter or "")
        if chapter and chapter == self.section:
            chapter = ""
        document = self.document if multi_document else ""
        parts = [p for p in (corpus_title, document, chapter, self.section, self.where()) if p]
        return ", ".join(parts)

    def to_dict(
        self,
        corpus_title: str = "",
        multi_document: bool = False,
        include_text: bool = True,
    ) -> dict[str, Any]:
        """Serialize the hit for JSON tool and API responses."""
        data: dict[str, Any] = {
            "id": self.id,
            "citation": self.citation(corpus_title, multi_document),
            "document": self.document,
            "chapter": self.chapter,
            "chapter_number": self.chapter_number,
            "section": self.section,
            "part": self.part,
            "location": self.where(),
            "is_code_heavy": self.code_ratio >= 0.4,
            "score": round(self.score, 6),
        }
        if include_text:
            data["text"] = self.text
        return data


def connect(path: Path | None = None, *, create: bool = False) -> sqlite3.Connection:
    """Open the SQLite index, optionally creating the parent directory.

    Args:
        path: Database path. Defaults to `config.DB_PATH`.
        create: When True, allow opening a database that does not exist yet.

    Returns:
        A connection with row factory and WAL mode enabled.

    Raises:
        FileNotFoundError: If the index is missing and `create` is False.
    """
    db_path = Path(path or config.DB_PATH)
    if not create and not db_path.exists():
        raise FileNotFoundError(
            f"Index not found at {db_path}. Run: python -m subject_matter_expert ingest"
        )
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def initialize(conn: sqlite3.Connection) -> None:
    """Create index tables if they do not already exist."""
    conn.executescript(SCHEMA)
    conn.commit()


def reset(conn: sqlite3.Connection) -> None:
    """Drop and recreate all index tables."""
    conn.executescript(
        "DROP TABLE IF EXISTS chunks_fts;"
        "DROP TABLE IF EXISTS chunks;"
        "DROP TABLE IF EXISTS units;"
        "DROP TABLE IF EXISTS meta;"
    )
    conn.commit()
    initialize(conn)


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    """Upsert a metadata key/value pair."""
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )


def get_meta(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    """Read a metadata value, returning `default` when absent."""
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def all_meta(conn: sqlite3.Connection) -> dict[str, str]:
    """Return the full metadata map."""
    return {row["key"]: row["value"] for row in conn.execute("SELECT key, value FROM meta")}


def insert_chunks(conn: sqlite3.Connection, chunks: Sequence[Chunk]) -> None:
    """Persist chunk rows without embeddings."""
    conn.executemany(
        "INSERT INTO chunks (text, title, number, part, chapter, chapter_number, document, "
        "loc_start, loc_end, printed_start, printed_end, locator, code_ratio, word_count) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                c.text,
                c.title,
                c.number,
                c.part,
                c.chapter,
                c.chapter_number,
                c.document,
                c.loc_start,
                c.loc_end,
                c.printed_start,
                c.printed_end,
                c.locator,
                c.code_ratio,
                c.word_count,
            )
            for c in chunks
        ],
    )
    conn.commit()


def insert_units(conn: sqlite3.Connection, units: Sequence[Unit]) -> None:
    """Persist outline units for table-of-contents navigation."""
    conn.executemany(
        "INSERT INTO units (title, number, part, chapter, chapter_number, document, "
        "loc_start, loc_end) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                u.title,
                u.number,
                u.part,
                u.chapter,
                u.chapter_number,
                u.document,
                u.lines[0].loc if u.lines else 0,
                u.lines[-1].loc if u.lines else 0,
            )
            for u in units
        ],
    )
    conn.commit()


def rebuild_fts(conn: sqlite3.Connection) -> None:
    """Rebuild the FTS5 content index from the chunks table."""
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    conn.commit()


def store_embeddings(conn: sqlite3.Connection, ids: list[int], matrix: np.ndarray) -> None:
    """Write embedding vectors for the given chunk ids."""
    payload = [
        (matrix[row].astype(np.float32).tobytes(), chunk_id) for row, chunk_id in enumerate(ids)
    ]
    conn.executemany("UPDATE chunks SET embedding = ? WHERE id = ?", payload)
    conn.commit()


def load_embeddings(conn: sqlite3.Connection) -> tuple[list[int], np.ndarray] | None:
    """Load all stored embeddings as an id list and matrix, or None if empty."""
    rows = conn.execute(
        "SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL ORDER BY id"
    ).fetchall()
    if not rows:
        return None
    ids = [row["id"] for row in rows]
    matrix = np.vstack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
    return ids, matrix


def _row_to_hit(row: sqlite3.Row, score: float = 0.0) -> Hit:
    return Hit(
        id=row["id"],
        text=row["text"],
        title=row["title"],
        number=row["number"],
        part=row["part"],
        chapter=row["chapter"],
        chapter_number=row["chapter_number"],
        document=row["document"],
        loc_start=row["loc_start"],
        loc_end=row["loc_end"],
        printed_start=row["printed_start"],
        printed_end=row["printed_end"],
        locator=row["locator"],
        code_ratio=row["code_ratio"],
        word_count=row["word_count"],
        score=score,
    )


def fetch_chunks(conn: sqlite3.Connection, ids: list[int]) -> dict[int, Hit]:
    """Fetch chunks by id and return them keyed by id."""
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE id IN ({placeholders})", ids
    ).fetchall()
    return {row["id"]: _row_to_hit(row) for row in rows}


def _fts_query(query: str, operator: str) -> str:
    tokens = _TOKEN.findall(query.lower())
    content = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    terms = content or tokens
    return f" {operator} ".join(f'"{token}"' for token in terms)


def keyword_search(conn: sqlite3.Connection, query: str, limit: int) -> list[tuple[int, float]]:
    """BM25 ranking; falls back from AND to OR when the strict query is too narrow."""
    results: list[tuple[int, float]] = []
    seen: set[int] = set()

    for operator in ("AND", "OR"):
        match = _fts_query(query, operator)
        if not match:
            break
        try:
            rows = conn.execute(
                "SELECT rowid AS id, bm25(chunks_fts, 1.0, 3.0) AS score "
                "FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
                (match, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            break
        for row in rows:
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            results.append((row["id"], -float(row["score"])))
        if len(results) >= limit:
            break
    return results[:limit]


def documents(conn: sqlite3.Connection) -> list[str]:
    """List distinct source document names in the index."""
    return [
        row["document"]
        for row in conn.execute(
            "SELECT DISTINCT document FROM chunks WHERE document IS NOT NULL ORDER BY document"
        )
    ]


def document_stats(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Per-source document counts for chunks, words, and sections."""
    by_doc: dict[str, dict[str, int]] = {}
    for row in conn.execute(
        "SELECT document, COUNT(*) AS chunks, SUM(word_count) AS words "
        "FROM chunks WHERE document IS NOT NULL GROUP BY document ORDER BY document"
    ):
        by_doc[row["document"]] = {
            "chunks": row["chunks"] or 0,
            "words": row["words"] or 0,
            "sections": 0,
        }
    for row in conn.execute(
        "SELECT document, COUNT(*) AS sections FROM units "
        "WHERE document IS NOT NULL GROUP BY document"
    ):
        name = row["document"]
        if name not in by_doc:
            by_doc[name] = {"chunks": 0, "words": 0, "sections": 0}
        by_doc[name]["sections"] = row["sections"] or 0
    return [
        {"document": name, **counts}
        for name, counts in sorted(by_doc.items(), key=lambda item: item[0])
    ]


def list_chapters(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return chapter outlines aggregated from stored units."""
    rows = conn.execute(
        "SELECT chapter_number, chapter, part, document, "
        "MIN(loc_start) AS start, MAX(loc_end) AS end "
        "FROM units WHERE chapter IS NOT NULL "
        "GROUP BY chapter_number, chapter, part, document ORDER BY document, start"
    ).fetchall()
    return [
        {
            "chapter_number": row["chapter_number"],
            "chapter": row["chapter"],
            "part": row["part"],
            "document": row["document"],
            "start": row["start"] + 1,
            "end": row["end"] + 1,
        }
        for row in rows
    ]


def list_sections(conn: sqlite3.Connection, chapter_number: int | None = None) -> list[dict[str, Any]]:
    """Return section headings, optionally restricted to one chapter."""
    sql = "SELECT number, title, chapter, chapter_number, document, loc_start FROM units"
    params: tuple[Any, ...] = ()
    if chapter_number is not None:
        sql += " WHERE chapter_number = ?"
        params = (chapter_number,)
    sql += " ORDER BY document, loc_start"
    return [
        {
            "section": f"{row['number']} {row['title']}".strip()
            if row["number"]
            else row["title"],
            "chapter": row["chapter"],
            "chapter_number": row["chapter_number"],
            "document": row["document"],
            "start": row["loc_start"] + 1,
        }
        for row in conn.execute(sql, params).fetchall()
    ]


def chunks_for_section(conn: sqlite3.Connection, section: str, limit: int = 12) -> list[Hit]:
    """Match a section by its number (2.3.1) or a title substring."""
    token = section.strip()
    rows = conn.execute(
        f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE number = ? ORDER BY loc_start, id LIMIT ?",
        (token, limit),
    ).fetchall()
    if not rows:
        rows = conn.execute(
            f"SELECT {CHUNK_COLUMNS} FROM chunks "
            "WHERE number LIKE ? OR title LIKE ? ORDER BY loc_start, id LIMIT ?",
            (f"{token}%", f"%{token}%", limit),
        ).fetchall()
    return [_row_to_hit(row) for row in rows]


def chunks_for_chapter(conn: sqlite3.Connection, chapter_number: int, limit: int = 40) -> list[Hit]:
    """Return chunks belonging to a chapter number."""
    rows = conn.execute(
        f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE chapter_number = ? "
        "ORDER BY loc_start, id LIMIT ?",
        (chapter_number, limit),
    ).fetchall()
    return [_row_to_hit(row) for row in rows]


def stats(conn: sqlite3.Connection) -> dict[str, Any]:
    """Summarize index contents and embedding coverage."""
    row = conn.execute(
        "SELECT COUNT(*) AS chunks, "
        "SUM(CASE WHEN embedding IS NOT NULL THEN 1 ELSE 0 END) AS embedded, "
        "SUM(word_count) AS words FROM chunks"
    ).fetchone()
    units = conn.execute("SELECT COUNT(*) AS n FROM units").fetchone()["n"]
    meta = all_meta(conn)
    return {
        "subject": meta.get("subject"),
        "corpus_title": meta.get("title"),
        "documents": documents(conn),
        "chunks": row["chunks"] or 0,
        "embedded_chunks": row["embedded"] or 0,
        "indexed_words": row["words"] or 0,
        "sections": units,
        "embedding_model": meta.get("embedding_model"),
        "ingested_at": meta.get("ingested_at"),
    }
