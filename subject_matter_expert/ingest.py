"""Build the search index from one or more source documents."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import config, embeddings, sources, store
from .identity import Identity


def build(
    source_paths: list[Path],
    db_path: Path | None = None,
    *,
    subject: str | None = None,
    title: str | None = None,
    description: str | None = None,
    with_embeddings: bool = True,
    model_name: str | None = None,
    verbose: bool = True,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Ingest sources into a fresh SQLite index.

    Args:
        source_paths: Files or directories to index.
        db_path: Optional destination database path.
        subject: Optional subject slug override.
        title: Optional corpus title override.
        description: Optional expertise description override.
        with_embeddings: When True, embed chunks if sentence-transformers is available.
        model_name: Optional embedding model override.
        verbose: Print progress to stdout when True.
        on_progress: Optional callback receiving progress messages.

    Returns:
        Index statistics from `store.stats`.

    Raises:
        ValueError: If no text could be extracted from the given sources.
    """
    def log(message: str) -> None:
        if verbose:
            print(message, flush=True)
        if on_progress is not None:
            on_progress(message)

    files = sources.collect_sources([Path(p) for p in source_paths])
    log(f"Reading {len(files)} source file(s) ...")

    chunks, units = sources.chunk_sources(files)
    if not chunks:
        raise ValueError("No text could be extracted from the given sources")

    # PDFs cite pages, text files cite lines. A mixed corpus is reported by the
    # majority, but each chunk carries its own locator for citations.
    page_chunks = sum(1 for c in chunks if c.locator == "page")
    locator = "page" if page_chunks * 2 >= len(chunks) else "line"

    identity = Identity.derive(
        files if len(files) == 1 else [Path(source_paths[0])],
        subject=subject,
        title=title,
        description=description,
        locator=locator,
    )
    log(f"Subject '{identity.subject}' from corpus '{identity.title}'")
    log(f"Extracted {len(chunks)} chunks from {len(units)} sections")

    conn = store.connect(db_path, create=True)
    try:
        store.reset(conn)
        store.insert_units(conn, units)
        store.insert_chunks(conn, chunks)
        store.rebuild_fts(conn)
        log("Keyword index built")

        model_used = None
        if with_embeddings:
            if not embeddings.available():
                log("sentence-transformers not installed; skipping embeddings")
            else:
                model_used = model_name or config.EMBEDDING_MODEL
                log(f"Embedding chunks with {model_used} (first run downloads the model) ...")
                rows = conn.execute("SELECT id, text FROM chunks ORDER BY id").fetchall()
                ids = [row["id"] for row in rows]
                matrix = embeddings.encode_documents([row["text"] for row in rows], model_used)
                store.store_embeddings(conn, ids, matrix)
                log(f"Stored {len(ids)} embeddings ({matrix.shape[1]} dims)")

        for key, value in identity.to_meta().items():
            store.set_meta(conn, key, value)
        store.set_meta(conn, "sources", "; ".join(f.name for f in files))
        store.set_meta(conn, "ingested_at", dt.datetime.now().isoformat(timespec="seconds"))
        if model_used:
            store.set_meta(conn, "embedding_model", model_used)
        conn.commit()

        summary = store.stats(conn)
        log(f"Done: {summary['chunks']} chunks, {summary['embedded_chunks']} embedded")
        return summary
    finally:
        conn.close()
