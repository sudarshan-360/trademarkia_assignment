"""
cache.py — Semantic cache built from first principles.

Design rationale
----------------
A naive string-equality cache fails for any real query workload because
"What are the best graphics cards?" and "Which GPUs are most recommended?"
are functionally identical but textually different.

This cache:
  1. Represents each entry as a unit-normalised embedding vector.
  2. On lookup, computes cosine similarity between the incoming query
     embedding and all cached entries. A similarity above SIMILARITY_THRESHOLD
     is declared a "hit" and the stored result is returned without re-computing.
  3. Uses cluster-partitioned storage to avoid O(N) linear scans as the
     cache grows. Only entries whose dominant cluster overlaps with the
     query's top clusters are checked — reducing expected comparisons from
     N to N/k.

The SIMILARITY_THRESHOLD is the critical design parameter:
  ─ 0.70 : Very permissive — catches distant paraphrases but introduces
           false positives (semantically different queries mapped to the
           same result). Increases hit rate at the cost of correctness.
  ─ 0.80 : Moderate — captures near-synonymous reformulations.
  ─ 0.85 : Default — balances hit rate and answer fidelity well for a
           news-retrieval task where queries are usually specific.
  ─ 0.90 : Conservative — only fires on very close paraphrases. Rarely
           wrong, but misses legitimate reuse opportunities.
  ─ 0.95 : Near-exact match only — essentially a string cache on embeddings.
           Sensible only if result freshness is critical.

Cluster-partitioned lookup
--------------------------
Each CacheEntry is stored in a bucket keyed by its dominant cluster.
On lookup we probe the dominant cluster of the incoming query, plus any
cluster where the query's membership > SECONDARY_CLUSTER_THRESHOLD.
Average comparisons ≈ N/k (k = number of clusters); worst case = N.

Eviction
--------
LRU eviction: when the cache exceeds MAX_CACHE_SIZE, the least-recently-
accessed entries (across all buckets) are removed first.

Thread safety
-------------
FastAPI uses async I/O; cache operations are synchronous Python (GIL held).
For a single-process deployment this is safe. For multi-worker deployments,
replace the dict with a process-shared structure (e.g. mmap + lock).
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import settings
from app.embeddings import cosine_similarity

# Minimum membership degree for a cluster to be included in the secondary probe
_SECONDARY_CLUSTER_THRESHOLD = 0.15


@dataclass
class CacheEntry:
    query: str
    embedding: np.ndarray          # unit-normalised, shape (EMBEDDING_DIM,)
    result: Dict[str, Any]         # the stored search result payload
    memberships: np.ndarray        # FCM memberships, shape (N_CLUSTERS,)
    dominant_cluster: int
    timestamp: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0


class SemanticCache:
    """
    Cluster-partitioned semantic cache with LRU eviction.

    Usage
    -----
    cache = SemanticCache(similarity_threshold=0.85)
    hit = cache.lookup(query_embedding, query_memberships)
    if hit is None:
        result = compute_result(...)
        cache.store(query, query_embedding, result, query_memberships)
    """

    def __init__(
        self,
        similarity_threshold: float = settings.SIMILARITY_THRESHOLD,
        max_size: int = settings.MAX_CACHE_SIZE,
    ):
        self.similarity_threshold = similarity_threshold
        self.max_size = max_size

        # Primary store: cluster_id → list of CacheEntry
        self._buckets: Dict[int, List[CacheEntry]] = defaultdict(list)

        # Global ordered list for LRU eviction (append = newest)
        self._all_entries: List[CacheEntry] = []

        # Stats
        self._hit_count: int = 0
        self._miss_count: int = 0

    # ── Lookup ─────────────────────────────────────────────────────────────────
    def lookup(
        self,
        query_embedding: np.ndarray,
        query_memberships: np.ndarray,
    ) -> Optional[CacheEntry]:
        """
        Search for a semantically equivalent cached entry.

        Algorithm
        ---------
        1. Identify candidate buckets from the query's membership distribution
           (dominant cluster + any cluster with membership > secondary threshold).
        2. Gather candidate entries from those buckets.
        3. Compute cosine similarity between query_embedding and each candidate.
        4. Return the entry with the highest similarity that exceeds the threshold.
           If no entry qualifies, return None (cache miss).

        The candidate-filtering step (1-2) means we compare against at most
        2–3 buckets' worth of entries, not the entire cache.
        """
        if not self._all_entries:
            self._miss_count += 1
            return None

        # ── Determine which buckets to probe ──────────────────────────────────
        probe_clusters = self._get_probe_clusters(query_memberships)

        candidates: List[CacheEntry] = []
        for cluster_id in probe_clusters:
            candidates.extend(self._buckets.get(cluster_id, []))

        if not candidates:
            self._miss_count += 1
            return None

        # ── Vectorised cosine similarity over all candidates ──────────────────
        candidate_embeddings = np.stack(
            [c.embedding for c in candidates], axis=0
        )  # (n_candidates, EMBEDDING_DIM)

        similarities = cosine_similarity(candidate_embeddings, query_embedding)
        # similarities shape: (n_candidates,)

        best_idx = int(np.argmax(similarities))
        best_sim = float(similarities[best_idx])

        if best_sim >= self.similarity_threshold:
            entry = candidates[best_idx]
            entry.last_accessed = time.time()
            entry.access_count += 1
            self._hit_count += 1
            return entry

        self._miss_count += 1
        return None

    # ── Store ──────────────────────────────────────────────────────────────────
    def store(
        self,
        query: str,
        embedding: np.ndarray,
        result: Dict[str, Any],
        memberships: np.ndarray,
    ) -> CacheEntry:
        """
        Add a new entry to the cache.

        If the cache is at capacity, evict the least recently accessed entry
        before inserting the new one.
        """
        dominant_cluster = int(np.argmax(memberships))
        entry = CacheEntry(
            query=query,
            embedding=embedding.copy(),
            result=result,
            memberships=memberships.copy(),
            dominant_cluster=dominant_cluster,
        )

        # Evict if necessary (LRU policy)
        if len(self._all_entries) >= self.max_size:
            self._evict_lru()

        self._buckets[dominant_cluster].append(entry)
        self._all_entries.append(entry)
        return entry

    # ── Admin ──────────────────────────────────────────────────────────────────
    def flush(self) -> None:
        """Clear all entries and reset stats."""
        self._buckets.clear()
        self._all_entries.clear()
        self._hit_count = 0
        self._miss_count = 0

    @property
    def stats(self) -> Dict[str, Any]:
        total = self._hit_count + self._miss_count
        return {
            "total_entries": len(self._all_entries),
            "hit_count": self._hit_count,
            "miss_count": self._miss_count,
            "hit_rate": round(self._hit_count / total, 4) if total > 0 else 0.0,
            "similarity_threshold": self.similarity_threshold,
            "bucket_sizes": {
                k: len(v) for k, v in self._buckets.items() if v
            },
        }

    # ── Internal helpers ───────────────────────────────────────────────────────
    def _get_probe_clusters(self, memberships: np.ndarray) -> List[int]:
        """
        Return cluster IDs to probe.
        Always includes the dominant cluster; adds any cluster whose
        membership > _SECONDARY_CLUSTER_THRESHOLD.
        """
        dominant = int(np.argmax(memberships))
        probes = {dominant}
        probes.update(
            int(i)
            for i, m in enumerate(memberships)
            if m > _SECONDARY_CLUSTER_THRESHOLD
        )
        return list(probes)

    def _evict_lru(self) -> None:
        """Remove the least-recently-accessed entry from cache and its bucket."""
        if not self._all_entries:
            return
        # Sort by last_accessed ascending; evict the oldest
        lru_entry = min(self._all_entries, key=lambda e: e.last_accessed)
        self._all_entries.remove(lru_entry)
        bucket = self._buckets[lru_entry.dominant_cluster]
        if lru_entry in bucket:
            bucket.remove(lru_entry)

    # ── Debug / analysis helpers ───────────────────────────────────────────────
    def entries_in_cluster(self, cluster_id: int) -> List[CacheEntry]:
        return list(self._buckets.get(cluster_id, []))

    def all_entries(self) -> List[CacheEntry]:
        return list(self._all_entries)

    def threshold_analysis(
        self,
        thresholds: List[float],
        test_queries: List[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[float, Dict[str, int]]:
        """
        Simulate cache behaviour at different similarity thresholds
        without modifying the live cache.

        Returns dict: threshold → {hits, misses} given the current cache state
        and the provided list of (embedding, memberships) test pairs.
        """
        results: Dict[float, Dict[str, int]] = {}
        for threshold in thresholds:
            hits = 0
            for emb, mem in test_queries:
                probe_clusters = self._get_probe_clusters(mem)
                candidates = []
                for cid in probe_clusters:
                    candidates.extend(self._buckets.get(cid, []))
                if candidates:
                    emb_matrix = np.stack([c.embedding for c in candidates])
                    sims = cosine_similarity(emb_matrix, emb)
                    if float(np.max(sims)) >= threshold:
                        hits += 1
            results[threshold] = {
                "hits": hits,
                "misses": len(test_queries) - hits,
                "hit_rate": round(hits / len(test_queries), 4) if test_queries else 0.0,
            }
        return results


# ── Module-level singleton (used by FastAPI app) ───────────────────────────────
_cache_instance: Optional[SemanticCache] = None


def get_cache() -> SemanticCache:
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = SemanticCache()
    return _cache_instance
