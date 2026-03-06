#!/usr/bin/env python3
"""
scripts/01_prepare_data.py
==========================
Fetch, clean, embed, and persist the 20 Newsgroups corpus.

Run once before starting the API:
    python scripts/01_prepare_data.py

What this does
--------------
1. Downloads the 20 Newsgroups dataset via scikit-learn (train + test split).
2. Applies deliberate cleaning to reduce noise.
3. Encodes each document with sentence-transformers (batch GPU/CPU).
4. Upserts everything into a ChromaDB persistent collection.

Cleaning decisions (justified)
-------------------------------
* remove_headers=True   : Email headers (From:, Subject:, Organization:,
                          X-Mailer: etc.) are artefacts of the distribution
                          channel, not document content. They introduce false
                          similarity between unrelated posts that share the
                          same mail server or author.

* remove_footers=True   : Standard signature blocks ("-- \nJohn Smith") and
                          mailing-list footers add no semantic signal and
                          inflate vocabulary with proper nouns.

* remove_quotes=True    : Quoted previous messages (lines starting with ">")
                          duplicate content from other posts. Including them
                          means the embedding of a reply is partly determined
                          by what the sender is replying to, which corrupts
                          cluster membership for the reply itself.

* min_length=50 chars   : After cleaning, some posts become nearly empty
                          (just a header removal). We drop these as they
                          cannot form meaningful embeddings and would act
                          as noisy outliers in clustering.

* max_length=2000 chars : SentenceTransformer has a 256-token window.
                          Truncating at 2000 characters ≈ 400 tokens (5 chars/token)
                          is sufficient — the semantic signal in long posts
                          is dominated by the opening paragraphs anyway.
                          This prevents wasted computation on boilerplate
                          at the tail of very long posts.

* No category filtering : All 20 categories are kept. The purpose of this
                          system is to *discover* structure, not impose it.
"""
import sys
import os
import re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from tqdm import tqdm

from app.config import settings
from app.embeddings import embed_texts
from app.vector_store import upsert_documents, collection_exists_and_populated, collection_size


# ── Config ─────────────────────────────────────────────────────────────────────
MIN_LENGTH = 50       # characters after cleaning
MAX_LENGTH = 2000     # characters; beyond this we truncate
BATCH_EMBED = 256     # documents per embedding batch


def clean_text(text: str) -> str:
    """
    Post-fetch text cleaning beyond sklearn's header/footer/quote removal.

    Operations:
    - Collapse runs of whitespace (3+ blank lines → 1)
    - Remove lines that are purely punctuation / dashes (horizontal rules)
    - Strip URLs (they add no semantic signal and fragment tokenisation)
    - Normalise Unicode dashes / quotes to ASCII equivalents
    """
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove email addresses (residual after header removal)
    text = re.sub(r'\S+@\S+\.\S+', '', text)
    # Remove horizontal rules (---- or ====)
    text = re.sub(r'^[-=_*]{3,}\s*$', '', text, flags=re.MULTILINE)
    # Collapse multiple blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Normalise whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def load_newsgroups() -> tuple:
    """
    Load both train and test splits with aggressive noise removal.
    Returns (texts, categories, target_names).
    """
    print("[data] Fetching 20 Newsgroups (train + test)...")
    common_kwargs = dict(
        subset="all",
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42,
    )
    dataset = fetch_20newsgroups(**common_kwargs)
    return dataset.data, dataset.target, dataset.target_names


def prepare_corpus(
    raw_texts: list,
    targets: np.ndarray,
    target_names: list,
) -> tuple:
    """
    Clean texts and filter out noise. Returns parallel lists:
    (cleaned_texts, doc_ids, metadatas).
    """
    cleaned_texts = []
    doc_ids = []
    metadatas = []

    dropped_short = 0
    total = len(raw_texts)

    for i, (text, target) in enumerate(tqdm(
        zip(raw_texts, targets),
        total=total,
        desc="Cleaning",
        ncols=80,
    )):
        text = clean_text(text)

        # Filter: too short after cleaning
        if len(text) < MIN_LENGTH:
            dropped_short += 1
            continue

        # Truncate long posts
        if len(text) > MAX_LENGTH:
            text = text[:MAX_LENGTH]

        doc_id = f"doc_{i:06d}"
        category = target_names[target]

        cleaned_texts.append(text)
        doc_ids.append(doc_id)
        metadatas.append({
            "category": category,
            "original_index": i,
            "text_length": len(text),
            # Cluster metadata will be filled in by script 02
            "dominant_cluster": -1,
        })

    print(
        f"[data] Kept {len(cleaned_texts):,} / {total:,} documents "
        f"(dropped {dropped_short:,} too-short)"
    )
    return cleaned_texts, doc_ids, metadatas


def embed_corpus(texts: list) -> np.ndarray:
    """Encode all documents. Returns (n, EMBEDDING_DIM) float32 array."""
    print(f"[embed] Encoding {len(texts):,} documents with {settings.EMBEDDING_MODEL}...")
    all_embeddings = []
    batch_size = BATCH_EMBED

    for start in tqdm(range(0, len(texts), batch_size), desc="Embedding batches", ncols=80):
        batch = texts[start : start + batch_size]
        embs = embed_texts(batch, show_progress=False)
        all_embeddings.append(embs)

    return np.vstack(all_embeddings).astype(np.float32)


def main():
    # Guard: don't re-embed if collection already exists
    if collection_exists_and_populated():
        size = collection_size()
        print(f"[data] ChromaDB collection already has {size:,} documents. Skipping.")
        print("       Delete data/chroma_db/ to force re-indexing.")
        return

    # 1. Load raw data
    raw_texts, targets, target_names = load_newsgroups()
    print(f"[data] Loaded {len(raw_texts):,} raw documents across {len(target_names)} categories")
    print(f"       Categories: {', '.join(target_names)}")

    # 2. Clean
    texts, doc_ids, metadatas = prepare_corpus(raw_texts, targets, target_names)

    # 3. Embed
    embeddings = embed_corpus(texts)
    print(f"[embed] Embedding matrix shape: {embeddings.shape}")

    # 4. Persist to ChromaDB
    print("[store] Upserting into ChromaDB...")
    Path(settings.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    upsert_documents(doc_ids, embeddings, texts, metadatas)
    print(f"[store] Done. Collection size: {collection_size():,}")

    # 5. Save embeddings array locally for clustering script
    emb_path = Path("models/embeddings.npy")
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, embeddings)

    ids_path = Path("models/doc_ids.npy")
    np.save(ids_path, np.array(doc_ids, dtype=object))

    print(f"[store] Embeddings saved → {emb_path}")
    print("[data] Script 01 complete. Run scripts/02_run_clustering.py next.")


if __name__ == "__main__":
    main()
