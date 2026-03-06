"""
vector_store.py — Thin wrapper around ChromaDB for the newsgroups corpus.

Design notes
------------
* ChromaDB was chosen over FAISS/Pinecone because it is:
    - persistent without a server (SQLite-backed flat files)
    - queryable with metadata filters (cluster_id, category)
    - easy to reset for testing (just delete the directory)
  For a production system with > 10 M docs, FAISS with an IVF index or
  a hosted vector DB would be better.

* Documents are stored with metadata:
    - doc_id       : unique string identifier
    - category     : original newsgroup label (for evaluation only)
    - dominant_cluster : int, the cluster with highest FCM membership
  Cluster metadata is added in a second pass after clustering is done.

* Cosine similarity is the distance metric (cosine space = inner product
  on unit-normalised vectors, which is what we store).
"""
from __future__ import annotations

import json
import numpy as np
from typing import Dict, List, Optional, Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings


# ── Client singleton ───────────────────────────────────────────────────────────
_client: Optional[chromadb.PersistentClient] = None


def get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client


def get_collection() -> chromadb.Collection:
    """Return (or create) the newsgroups collection."""
    client = get_client()
    collection = client.get_or_create_collection(
        name=settings.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},   # cosine distance
    )
    return collection


# ── Write operations ───────────────────────────────────────────────────────────
def upsert_documents(
    ids: List[str],
    embeddings: np.ndarray,
    documents: List[str],
    metadatas: List[Dict[str, Any]],
    batch_size: int = 512,
) -> None:
    """
    Upsert documents into the collection in batches.
    ChromaDB has a practical limit of ~5 000 per call; we use 512 to be safe.
    """
    collection = get_collection()
    total = len(ids)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        collection.upsert(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"[vector_store] Upserted {end}/{total} documents", end="\r")
    print()


def update_cluster_metadata(
    ids: List[str],
    dominant_clusters: List[int],
    memberships: np.ndarray,
    batch_size: int = 512,
) -> None:
    """
    Attach cluster assignments to existing documents.
    Called in a second pass after FCM has converged.
    Membership distributions are stored as JSON strings (ChromaDB only
    supports scalar metadata values natively).
    """
    collection = get_collection()
    total = len(ids)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_ids = ids[start:end]
        batch_meta = [
            {
                "dominant_cluster": int(dominant_clusters[i]),
                "memberships": json.dumps(
                    memberships[i].tolist()
                ),
            }
            for i in range(start, end)
        ]
        # Use collection.update() for metadata-only changes — unlike upsert(),
        # update() does NOT require embeddings/documents to be re-supplied.
        existing = collection.get(ids=batch_ids, include=["metadatas"])
        merged_meta = []
        for j, meta in enumerate(existing["metadatas"]):
            merged = dict(meta)
            merged.update(batch_meta[j])
            merged_meta.append(merged)
        collection.update(ids=batch_ids, metadatas=merged_meta)
        print(f"[vector_store] Updated cluster metadata {end}/{total}", end="\r")
    print()


# ── Read operations ────────────────────────────────────────────────────────────
def query_similar(
    query_embedding: np.ndarray,
    top_k: int = settings.TOP_K_RESULTS,
    cluster_filter: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Return the top_k most similar documents to query_embedding.

    Parameters
    ----------
    query_embedding : 1-D float32 array of length EMBEDDING_DIM
    top_k           : number of results to return
    cluster_filter  : if set, restrict results to documents in that cluster
                      (uses ChromaDB metadata `where` filter)

    Returns
    -------
    List of dicts with keys: id, document, distance, metadata
    """
    collection = get_collection()
    where_clause = (
        {"dominant_cluster": {"$eq": cluster_filter}}
        if cluster_filter is not None
        else None
    )
    kwargs: Dict[str, Any] = dict(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    if where_clause:
        kwargs["where"] = where_clause

    results = collection.query(**kwargs)

    output = []
    for i in range(len(results["ids"][0])):
        output.append(
            {
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "distance": results["distances"][0][i],  # cosine distance (lower = more similar)
                "similarity": 1 - results["distances"][0][i],
                "metadata": results["metadatas"][0][i],
            }
        )
    return output


def collection_size() -> int:
    return get_collection().count()


def collection_exists_and_populated() -> bool:
    try:
        return get_collection().count() > 0
    except Exception:
        return False