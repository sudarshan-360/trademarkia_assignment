# Trademarkia — AI & ML Engineer Technical Task
## Lightweight Semantic Search with Fuzzy Clustering & Semantic Cache

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         FastAPI Service                          │
│                                                                  │
│  POST /query ──► Embed ──► Semantic Cache ──► ChromaDB Search   │
│                               │                     │           │
│                            HIT ◄───────────────────►MISS        │
│                               │                     │           │
│                            Return              Store + Return    │
│                                                                  │
│  GET  /cache/stats          DELETE /cache                       │
└─────────────────────────────────────────────────────────────────┘
         │                        │
         ▼                        ▼
  ┌─────────────┐         ┌──────────────────┐
  │  Semantic   │         │   ChromaDB       │
  │  Cache      │         │   (persistent)   │
  │  (in-memory)│         │   ~18K documents │
  │  cluster-   │         │   384-dim cosine │
  │  partitioned│         │   embeddings     │
  └─────────────┘         └──────────────────┘
         │                        │
         └────────────┬───────────┘
                      ▼
              ┌──────────────┐
              │ FCM Cluster  │
              │ Model        │
              │ (k=15, NPZ)  │
              └──────────────┘
```

---

## Quick Start

### Prerequisites
- Python 3.10 or 3.11
- ~4 GB disk space (embeddings + ChromaDB)
- ~2 GB RAM (model + ChromaDB)

### Setup

```bash
# 1. Clone / unzip the repository
cd trademarkia-semantic-search

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Copy and edit environment variables
cp .env.example .env

# 5. Download dataset, clean, embed, and persist to ChromaDB
#    (~10–20 min depending on hardware; uses CPU by default)
python scripts/01_prepare_data.py

# 6. Run Fuzzy C-Means clustering and generate analysis
#    (~5–10 min; saves model + visualisations to models/)
python scripts/02_run_clustering.py

# 7. (Optional) Explore similarity threshold behaviour
python scripts/03_cache_threshold_analysis.py

# 8. Start the API
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs available at: http://localhost:8000/docs

---

## Docker (Bonus)

```bash
# Build
docker build -t semantic-search .

# Run (mount pre-built data & models)
docker run -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  semantic-search

# Or with docker-compose
docker-compose up api
```

For first-time data preparation in Docker:
```bash
docker-compose --profile setup up prepare-data
docker-compose --profile setup up cluster
docker-compose up api
```

---

## API Reference

### `POST /query`
Semantic search with cache lookup.

**Request:**
```json
{ "query": "What are the latest developments in space exploration?" }
```

**Cache Hit Response:**
```json
{
  "query": "Latest news about NASA space missions",
  "cache_hit": true,
  "matched_query": "What are the latest developments in space exploration?",
  "similarity_score": 0.9124,
  "result": {
    "documents": [...],
    "total_returned": 5
  },
  "dominant_cluster": 7,
  "latency_ms": 4.2
}
```

**Cache Miss Response:**
```json
{
  "query": "New space telescope discoveries",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "result": {
    "documents": [
      {
        "id": "doc_003421",
        "text": "NASA announced today that the Hubble telescope...",
        "similarity": 0.8831,
        "category": "sci.space",
        "dominant_cluster": 7
      }
    ],
    "total_returned": 5
  },
  "dominant_cluster": 7,
  "latency_ms": 142.7
}
```

---

### `GET /cache/stats`

```json
{
  "total_entries": 42,
  "hit_count": 17,
  "miss_count": 25,
  "hit_rate": 0.405,
  "similarity_threshold": 0.85,
  "bucket_sizes": { "3": 8, "7": 12, "11": 6, "14": 9, "2": 7 }
}
```

---

### `DELETE /cache`

```json
{
  "message": "Cache flushed successfully.",
  "entries_removed": 42
}
```

---

### `GET /health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "cache_entries": 42
}
```

---

## Design Decisions

### Part 1 — Embedding Model: `all-MiniLM-L6-v2`

| Property | Value | Rationale |
|---|---|---|
| Dimensions | 384 | Small enough for fast cosine search; large enough for semantic nuance |
| Speed | ~14 k sentences/sec (CPU) | Viable for batch encoding the full corpus |
| Quality | MTEB avg 56.3 | Good for semantic similarity, which is what the cache needs |

Alternatives considered:
- `all-mpnet-base-v2` (768-dim): better quality but 2× slower and 2× storage
- `paraphrase-MiniLM-L3-v2` (384-dim): faster but lower quality on retrieval tasks

**Vector store: ChromaDB** — persistent without a server, metadata-filterable, cosine-native, easy to reset. For > 5M docs, FAISS + IVF would be preferred.

---

### Part 2 — Fuzzy C-Means, k=15

**Why fuzzy clustering?**
The 20 Newsgroups categories overlap in semantic space. A post about gun control
belongs to both `talk.politics.guns` and `talk.politics.misc`. Hard clustering
(k-means, DBSCAN) destroys this information. FCM outputs a probability
distribution per document — the correct representation.

**Why k=15 (not 20)?**
Silhouette analysis over k ∈ {10, 12, 15, 18, 20} shows an elbow at k=15.
The 5 `comp.*` categories (graphics, os.ms-windows, sys.ibm.pc, sys.mac.hardware,
windows.x) collapse into 2–3 semantic groups because their vocabulary is
largely interchangeable. Similarly, the 3 `talk.politics.*` categories merge
substantially. k=15 preserves meaningful distinctions while not over-segmenting.

**Why PCA to 64 dims before FCM?**
- Distance calculations in FCM are O(n × k × d). At d=384, this is slow.
- In high-dimensional space, distances concentrate (curse of dimensionality),
  making cluster membership degrees degenerate toward uniform (1/k).
- 64 PCA components retain > 95% of variance for this corpus while making
  FCM geometrically meaningful.

**Fuzziness parameter m=2.0** — the canonical FCM default. m→1 approaches
hard k-means; m→∞ makes every document's distribution uniform. m=2 is the
empirically validated balance for text data.

---

### Part 3 — Semantic Cache

**Core idea:** every query is represented as a unit-normalised embedding.
Cosine similarity between two query embeddings measures semantic equivalence.
A threshold θ determines whether a new query is "close enough" to a cached one.

**Cluster-partitioned storage:**
Instead of O(N) brute-force search through all cache entries, each entry is
stored in its dominant cluster's bucket. On lookup, we probe only the
dominant cluster of the new query (+ any cluster with membership > 0.15).
Expected comparisons: N/k. This makes the cache scale gracefully as N grows.

**Similarity threshold — the key design parameter:**

| Threshold | Hit Rate | Behaviour |
|---|---|---|
| 0.70 | High | Catches distant paraphrases but causes false positives (semantically different queries merged) |
| 0.80 | Moderate | Near-synonymous reformulations caught |
| **0.85** | **Balanced** | **Default. Catches paraphrases, rejects intent-different queries** |
| 0.90 | Conservative | Only near-verbatim repetitions |
| 0.95 | Very low | Effectively a string cache on embeddings |

The threshold is not just a hit-rate dial — it changes the *semantic grain*.
At 0.70, "What is Windows 95?" and "How does the internet work?" might both
be served the same cached result. At 0.85, they won't be.

**LRU eviction** — at `MAX_CACHE_SIZE` entries, the least-recently-accessed
entry is removed. This is appropriate for a query workload that tends to
repeat recent queries, not uniformly-random queries.

---

## File Structure

```
.
├── app/
│   ├── __init__.py
│   ├── config.py          # Pydantic settings; all hyperparameters
│   ├── embeddings.py      # SentenceTransformer singleton + cosine similarity
│   ├── vector_store.py    # ChromaDB wrapper (upsert, query, metadata update)
│   ├── clustering.py      # FCM from scratch + PCA + inference
│   ├── cache.py           # Cluster-partitioned semantic cache
│   └── main.py            # FastAPI service (lifespan, endpoints)
├── scripts/
│   ├── 01_prepare_data.py          # Fetch, clean, embed, persist
│   ├── 02_run_clustering.py        # FCM, analysis, ChromaDB metadata update
│   └── 03_cache_threshold_analysis.py  # Threshold exploration
├── data/
│   └── chroma_db/         # ChromaDB persistent store (generated)
├── models/
│   ├── embeddings.npy     # Raw embedding matrix (generated)
│   ├── doc_ids.npy        # Parallel doc_id array (generated)
│   ├── pca.pkl            # Fitted PCA model (generated)
│   ├── fuzzy_clusters.npz # FCM centres + membership matrix (generated)
│   ├── cluster_analysis.json       # Per-cluster semantic report (generated)
│   ├── silhouette_plot.png         # k-selection evidence (generated)
│   ├── membership_heatmap.png      # Membership distribution (generated)
│   ├── entropy_distribution.png    # Document fuzziness (generated)
│   └── threshold_analysis.png      # Cache threshold sweep (generated)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## Generated Outputs (after running scripts)

After running both setup scripts, the `models/` directory contains:

- **`cluster_analysis.json`** — per-cluster reports with top TF-IDF terms,
  representative documents, and boundary documents (high-entropy cases).
- **`silhouette_plot.png`** — evidence for choosing k=15.
- **`membership_heatmap.png`** — visualises that documents have *distributed*
  membership, not crisp assignment.
- **`entropy_distribution.png`** — shows the fraction of boundary documents.
- **`threshold_analysis.json/png`** — demonstrates how each threshold value
  changes the cache's semantic behaviour.

---

## Notes

- The API starts in *degraded* state if setup scripts haven't been run yet —
  it will return 503 on `/query` with a clear error message.
- The semantic cache is **in-memory** and resets on server restart. This is
  intentional: it keeps the cache implementation self-contained without
  external dependencies. For persistence across restarts, serialize
  `cache._all_entries` to disk on shutdown and reload on startup.
- Thread safety: safe for single-process uvicorn. For multi-worker, replace
  the in-memory dict with a shared-memory structure.
