"""Hybrid retrieval: BM25 + optional dense vectors fused with reciprocal rank fusion."""

from __future__ import annotations

import sqlite3
import threading

import numpy as np

from . import embeddings, store
from .store import Hit

RRF_K = 60  # standard reciprocal rank fusion damping constant
CANDIDATE_MULTIPLIER = 4

_vector_lock = threading.Lock()
# Keyed by database file: one process can serve several indexes at once, so a
# single shared cache would hand one subject's vectors to another.
_vector_cache: dict[str, tuple[list[int], np.ndarray] | None] = {}


def _database_key(conn: sqlite3.Connection) -> str:
    for _, name, path in conn.execute("PRAGMA database_list"):
        if name == "main":
            return path or f"anon:{id(conn)}"
    return f"anon:{id(conn)}"


def _vectors(conn: sqlite3.Connection) -> tuple[list[int], np.ndarray] | None:
    key = _database_key(conn)
    with _vector_lock:
        if key not in _vector_cache:
            _vector_cache[key] = store.load_embeddings(conn)
        return _vector_cache[key]


def invalidate(conn: sqlite3.Connection) -> None:
    """Drop cached vectors after the underlying index has been rebuilt."""
    with _vector_lock:
        _vector_cache.pop(_database_key(conn), None)


def vector_search_available(conn: sqlite3.Connection) -> bool:
    """Return whether dense vectors and the embedding library are both available."""
    return _vectors(conn) is not None and embeddings.available()


def _semantic_search(conn: sqlite3.Connection, query: str, limit: int) -> list[tuple[int, float]]:
    loaded = _vectors(conn)
    if loaded is None:
        return []
    ids, matrix = loaded
    try:
        vector = embeddings.encode_query(query, store.get_meta(conn, "embedding_model"))
    except RuntimeError:
        return []
    if vector.shape[0] != matrix.shape[1]:
        return []
    scores = matrix @ vector
    top = np.argsort(-scores)[:limit]
    return [(ids[i], float(scores[i])) for i in top]


def _fuse(rankings: list[list[tuple[int, float]]], weights: list[float]) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, (chunk_id, _) in enumerate(ranking):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (RRF_K + rank + 1)
    return fused


def search(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 8,
    *,
    prefer_code: bool = False,
    chapter_number: int | None = None,
    document: str | None = None,
    semantic: bool = True,
) -> list[Hit]:
    """Retrieve ranked passages using hybrid keyword and optional semantic search.

    Args:
        conn: Open index connection.
        query: Natural-language question or keyword query.
        limit: Maximum number of hits to return.
        prefer_code: Bias scores toward code-heavy chunks when True.
        chapter_number: Optional chapter filter.
        document: Optional source-document filter.
        semantic: When False, skip dense retrieval entirely.

    Returns:
        Hits sorted by fused score, highest first.
    """
    candidates = max(limit * CANDIDATE_MULTIPLIER, 20)

    keyword = store.keyword_search(conn, query, candidates)
    dense = _semantic_search(conn, query, candidates) if semantic else []

    if not keyword and not dense:
        return []

    fused = _fuse([keyword, dense], [1.0, 1.0 if dense else 0.0])
    hits = store.fetch_chunks(conn, list(fused))

    results: list[Hit] = []
    for chunk_id, score in fused.items():
        hit = hits.get(chunk_id)
        if hit is None:
            continue
        if chapter_number is not None and hit.chapter_number != chapter_number:
            continue
        if document is not None and hit.document != document:
            continue
        # Nudge rather than filter, so a code-only request still returns prose
        # explanations when the corpus has no matching listing.
        if prefer_code:
            score *= 1.0 + hit.code_ratio
        elif hit.code_ratio > 0.85:
            score *= 0.85
        hit.score = score
        results.append(hit)

    results.sort(key=lambda h: h.score, reverse=True)
    return results[:limit]
