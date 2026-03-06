"""
config.py — Central configuration for the semantic search system.

All tunables are exposed here and can be overridden via environment variables
or a .env file. This keeps magic numbers out of the business logic and makes
hyperparameter sweeps trivial.
"""
from pydantic_settings import BaseSettings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # ── Embedding ──────────────────────────────────────────────────────────
    # all-MiniLM-L6-v2: 384-dim, fast inference, good semantic quality.
    # Chosen over larger models (e.g. all-mpnet-base-v2) because the
    # downstream task (cache lookup + cluster search) cares more about
    # relative similarity than absolute accuracy, and inference speed
    # matters for a live API. 384 dims also keeps ChromaDB storage lean.
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384
    BATCH_SIZE: int = 256          # Batch size for encoding; tune to VRAM

    # ── Vector Store (ChromaDB) ────────────────────────────────────────────
    CHROMA_PERSIST_DIR: str = str(BASE_DIR / "data" / "chroma_db")
    COLLECTION_NAME: str = "newsgroups_v1"

    # ── Dimensionality Reduction (before clustering) ───────────────────────
    # PCA to 64 dims before FCM. Doing FCM directly in 384-dim space is
    # expensive (distance calculations) and suffers from the curse of
    # dimensionality — cluster boundaries become meaningless. 64 dims retain
    # ~95 % of variance for this corpus while making FCM tractable.
    PCA_COMPONENTS: int = 64
    PCA_MODEL_PATH: str = str(BASE_DIR / "models" / "pca.pkl")

    # ── Fuzzy C-Means Clustering ───────────────────────────────────────────
    # N_CLUSTERS chosen via silhouette analysis (see scripts/02_run_clustering.py).
    # The 20 labelled categories collapse into ~15 semantic groups because
    # several comp.* groups share vocabulary and some sci.* / talk.* groups
    # overlap in actual content.
    N_CLUSTERS: int = 15
    FUZZ_M: float = 2.0            # Fuzziness exponent; m=2 is the FCM standard
    FCM_MAX_ITER: int = 150
    FCM_TOL: float = 1e-4
    CLUSTER_MODEL_PATH: str = str(BASE_DIR / "models" / "fuzzy_clusters.npz")

    # ── Semantic Cache ─────────────────────────────────────────────────────
    # SIMILARITY_THRESHOLD is THE key tunable (explored in Part 3 analysis).
    # 0.85 is the production default — it catches paraphrases and minor
    # reformulations while rejecting queries with genuinely different intent.
    SIMILARITY_THRESHOLD: float = 0.85
    MAX_CACHE_SIZE: int = 2000     # Hard cap; LRU eviction above this

    # Number of top-k results to return from vector search on cache miss
    TOP_K_RESULTS: int = 5

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
