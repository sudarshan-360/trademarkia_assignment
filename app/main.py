"""
main.py — FastAPI service exposing the semantic search + cache endpoints.

Startup behaviour
-----------------
On startup the app:
  1. Checks that the ChromaDB collection is populated (run script 01 first).
  2. Loads the FCM cluster model (run script 02 first).
  3. Initialises the in-memory semantic cache with the configured threshold.

All three endpoints share the same cache and cluster-model state via
module-level singletons. This is safe for single-process deployments
(the default `uvicorn app.main:app` invocation).

Endpoints
---------
POST   /query          — semantic search with cache lookup
GET    /cache/stats    — cache health metrics
DELETE /cache          — flush cache and reset counters
GET    /health         — liveness probe
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.cache import SemanticCache, get_cache
from app.clustering import (
    cluster_model_exists,
    load_cluster_model,
    load_pca,
    predict_memberships,
)
from app.config import settings
from app.embeddings import embed_query
from app.vector_store import collection_exists_and_populated, query_similar


# ── State container ────────────────────────────────────────────────────────────
class AppState:
    cache: SemanticCache
    centers: np.ndarray
    memberships_db: np.ndarray   # stored memberships for the corpus (not used at runtime)
    doc_ids: list
    pca: Any
    ready: bool = False


state = AppState()


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and initialise cache on startup."""
    print("[startup] Initialising semantic search service...")

    # 1. Vector store check
    if not collection_exists_and_populated():
        print(
            "[startup] WARNING: ChromaDB collection is empty. "
            "Run scripts/01_prepare_data.py first."
        )

    # 2. Load cluster model
    if cluster_model_exists():
        centers, memberships_db, doc_ids = load_cluster_model()
        pca = load_pca()
        state.centers = centers
        state.memberships_db = memberships_db
        state.doc_ids = doc_ids
        state.pca = pca
        state.ready = True
        print(
            f"[startup] Cluster model loaded: "
            f"{centers.shape[0]} clusters, {len(doc_ids)} documents"
        )
    else:
        print(
            "[startup] WARNING: Cluster model not found. "
            "Run scripts/02_run_clustering.py first."
        )

    # 3. Semantic cache (starts empty; populated as queries come in)
    state.cache = get_cache()
    print(
        f"[startup] Semantic cache initialised "
        f"(threshold={settings.SIMILARITY_THRESHOLD})"
    )

    yield  # ←── app runs here

    print("[shutdown] Shutting down. Cache will not be persisted.")


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Newsgroups Semantic Search",
    description=(
        "Lightweight semantic search over the 20 Newsgroups corpus. "
        "Powered by sentence-transformers, ChromaDB, Fuzzy C-Means, "
        "and a cluster-partitioned semantic cache."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ─────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str

    class Config:
        json_schema_extra = {
            "example": {"query": "What are the latest developments in space exploration?"}
        }


class QueryResponse(BaseModel):
    query: str
    cache_hit: bool
    matched_query: Optional[str]
    similarity_score: Optional[float]
    result: Any
    dominant_cluster: int
    latency_ms: float


class CacheStatsResponse(BaseModel):
    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float
    similarity_threshold: float
    bucket_sizes: Dict[str, int]


# ── Helpers ────────────────────────────────────────────────────────────────────
def _require_ready():
    if not state.ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "Service not ready. "
                "Run scripts/01_prepare_data.py and scripts/02_run_clustering.py first."
            ),
        )


def _build_result(hits: list) -> Dict[str, Any]:
    """Format ChromaDB query results into a clean response payload."""
    return {
        "documents": [
            {
                "id": h["id"],
                "text": h["document"][:500] + ("..." if len(h["document"]) > 500 else ""),
                "similarity": round(h["similarity"], 4),
                "category": h["metadata"].get("category", "unknown"),
                "dominant_cluster": h["metadata"].get("dominant_cluster", -1),
            }
            for h in hits
        ],
        "total_returned": len(hits),
    }


# ── POST /query ────────────────────────────────────────────────────────────────
@app.post("/query", response_model=QueryResponse, summary="Semantic search with cache")
async def query_endpoint(request: QueryRequest):
    """
    Embed the query, check the semantic cache, and return top-k results.

    **Cache hit**: If a semantically equivalent query was seen before
    (cosine similarity ≥ threshold), return the stored result immediately.

    **Cache miss**: Embed → cluster → search ChromaDB → cache result → return.
    """
    _require_ready()

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    t0 = time.perf_counter()

    # ── Embed query ────────────────────────────────────────────────────────────
    query_embedding = embed_query(request.query)

    # ── Compute cluster memberships for this query ─────────────────────────────
    memberships = predict_memberships(
        query_embedding, state.centers, pca=state.pca
    )
    dominant_cluster = int(np.argmax(memberships))

    # ── Check semantic cache ───────────────────────────────────────────────────
    cache_entry = state.cache.lookup(query_embedding, memberships)

    if cache_entry is not None:
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return QueryResponse(
            query=request.query,
            cache_hit=True,
            matched_query=cache_entry.query,
            similarity_score=round(
                float(
                    np.dot(query_embedding, cache_entry.embedding)
                ),
                4,
            ),
            result=cache_entry.result,
            dominant_cluster=cache_entry.dominant_cluster,
            latency_ms=latency_ms,
        )

    # ── Cache miss: query vector store ────────────────────────────────────────
    hits = query_similar(query_embedding, top_k=settings.TOP_K_RESULTS)
    result = _build_result(hits)

    # ── Store in cache ────────────────────────────────────────────────────────
    state.cache.store(
        query=request.query,
        embedding=query_embedding,
        result=result,
        memberships=memberships,
    )

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return QueryResponse(
        query=request.query,
        cache_hit=False,
        matched_query=None,
        similarity_score=None,
        result=result,
        dominant_cluster=dominant_cluster,
        latency_ms=latency_ms,
    )


# ── GET /cache/stats ───────────────────────────────────────────────────────────
@app.get(
    "/cache/stats",
    response_model=CacheStatsResponse,
    summary="Current cache statistics",
)
async def cache_stats():
    """
    Return the current state of the semantic cache.

    - **total_entries**: number of queries stored
    - **hit_count** / **miss_count**: cumulative since last flush
    - **hit_rate**: hits / (hits + misses)
    - **bucket_sizes**: how entries are distributed across clusters
    """
    stats = state.cache.stats
    return CacheStatsResponse(**stats)


# ── DELETE /cache ──────────────────────────────────────────────────────────────
@app.delete("/cache", summary="Flush the semantic cache")
async def flush_cache():
    """
    Clear all entries from the semantic cache and reset hit/miss counters.
    The underlying ChromaDB vector store is **not** affected.
    """
    before = state.cache.stats["total_entries"]
    state.cache.flush()
    return JSONResponse(
        content={
            "message": "Cache flushed successfully.",
            "entries_removed": before,
        }
    )


# ── GET /health ────────────────────────────────────────────────────────────────
@app.get("/health", summary="Liveness probe")
async def health():
    """Simple health check for container orchestration."""
    return {
        "status": "ok" if state.ready else "degraded",
        "model_loaded": state.ready,
        "cache_entries": state.cache.stats["total_entries"] if state.cache else 0,
    }


# ── GET / ──────────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root():
    return {
        "service": "Newsgroups Semantic Search",
        "docs": "/docs",
        "health": "/health",
    }
