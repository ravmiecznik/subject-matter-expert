"""Optional local embeddings. The server degrades to keyword-only when absent."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import config

_model: Any | None = None
_load_error: str | None = None

# bge-style models expect an asymmetric instruction on the query side only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def available() -> bool:
    """Return whether sentence-transformers can be imported."""
    try:
        import sentence_transformers  # noqa: F401
    except Exception:
        return False
    return True


def load(model_name: str | None = None) -> Any:
    """Load and cache the sentence-transformers embedding model.

    Args:
        model_name: Optional model id. Defaults to `config.EMBEDDING_MODEL`.

    Returns:
        The loaded SentenceTransformer instance.

    Raises:
        RuntimeError: If sentence-transformers is not installed.
    """
    global _model, _load_error
    if _model is not None:
        return _model
    if _load_error is not None:
        raise RuntimeError(_load_error)
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        _load_error = (
            "sentence-transformers is not installed. Install it with "
            "`pip install '.[embeddings]'` or run with keyword-only search."
        )
        raise RuntimeError(_load_error) from exc
    _model = SentenceTransformer(model_name or config.EMBEDDING_MODEL)
    return _model


def encode_documents(
    texts: list[str], model_name: str | None = None, batch_size: int = 32
) -> np.ndarray:
    """Embed document passages as L2-normalized float32 vectors."""
    model = load(model_name)
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)


def encode_query(query: str, model_name: str | None = None) -> np.ndarray:
    """Embed a search query with the model's asymmetric query prefix."""
    model = load(model_name)
    vector = model.encode(
        [QUERY_PREFIX + query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vector[0].astype(np.float32)
