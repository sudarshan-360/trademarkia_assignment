"""
embeddings.py — Singleton wrapper around SentenceTransformer.

Keeping a single model instance alive across the process lifetime avoids the
~1 s model-load penalty on every request. The instance is created lazily so
import-time is cheap even in scripts that don't need inference.
"""
from __future__ import annotations

import numpy as np
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from typing import List, Union

from app.config import settings


# ── Singleton factory ──────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the embedding model exactly once per process."""
    print(f"[embeddings] Loading model: {settings.EMBEDDING_MODEL}")
    model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return model


# ── Public API ─────────────────────────────────────────────────────────────────
def embed_texts(
    texts: List[str],
    batch_size: int = settings.BATCH_SIZE,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Encode a list of strings into L2-normalised embedding vectors.

    Returns
    -------
    np.ndarray of shape (len(texts), EMBEDDING_DIM), dtype float32.
    Vectors are unit-normalised so cosine similarity == dot product,
    which is faster and the metric ChromaDB uses by default.
    """
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,   # unit norm → cosine = dot product
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    """Embed a single query string. Returns shape (EMBEDDING_DIM,)."""
    return embed_texts([text])[0]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two vectors (or a matrix and a vector).

    If a.ndim == 2, returns shape (n,) — similarities of each row to b.
    Both inputs are assumed to be already L2-normalised (as produced by
    embed_texts), so this is just the dot product.
    """
    if a.ndim == 1:
        return float(np.dot(a, b))
    return (a @ b).astype(float)


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Pairwise cosine similarities between rows of a and rows of b.
    Returns shape (len(a), len(b)).
    Assumes unit-normalised inputs.
    """
    return (a @ b.T).astype(np.float32)
