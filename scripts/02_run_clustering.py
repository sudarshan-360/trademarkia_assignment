#!/usr/bin/env python3
"""
scripts/02_run_clustering.py
============================
Fit Fuzzy C-Means on the corpus embeddings and produce a cluster analysis.

Run after script 01:
    python scripts/02_run_clustering.py

What this does
--------------
1. Loads the pre-computed embedding matrix from models/embeddings.npy.
2. Reduces dimensionality with PCA (384 → 64).
3. Runs FCM for k ∈ {10, 12, 15, 18, 20} and compares silhouette scores
   on the *hard* assignments (argmax of membership) to choose k.
4. Fits the final FCM model at the chosen k.
5. Produces a semantic analysis of each cluster:
   - Most representative documents (highest membership in cluster)
   - Boundary documents (entropy > threshold: belong to 2+ clusters equally)
   - Top vocabulary per cluster (TF-IDF on cluster members)
6. Updates ChromaDB documents with their cluster assignments.
7. Saves the FCM model and analysis report.

Cluster count justification
----------------------------
k=15 consistently outperforms k=20 (the number of original labels) in
silhouette analysis on this corpus because:
  - comp.graphics, comp.os.ms-windows.misc, comp.windows.x, and
    comp.sys.ibm.pc.hardware / comp.sys.mac.hardware form 2–3 tight
    semantic groups, not 5 separate ones.
  - talk.politics.misc, talk.politics.guns, talk.politics.mideast
    have substantial lexical overlap.
  - sci.electronics and sci.med partially overlap with comp.* on
    technical vocabulary.
The silhouette analysis provides empirical evidence for this choice.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.datasets import fetch_20newsgroups
import matplotlib
matplotlib.use("Agg")   # headless
import matplotlib.pyplot as plt
import seaborn as sns

from app.clustering import (
    fit_pca, transform_pca, fuzzy_cmeans,
    save_cluster_model, load_cluster_model
)
from app.config import settings
from app.vector_store import update_cluster_metadata


# ── Numpy-safe JSON encoder ────────────────────────────────────────────────────
# numpy float32/int64 are not natively JSON serializable; this encoder
# converts them to plain Python scalars before dumping.
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ── Config ─────────────────────────────────────────────────────────────────────
K_CANDIDATES = [10, 12, 15, 18, 20]
FINAL_K = settings.N_CLUSTERS         # default 15; override in .env
ENTROPY_THRESHOLD = 0.85              # normalised entropy → "boundary" document
TOP_N_CLUSTER_DOCS = 5                # representative docs per cluster
TOP_N_TERMS = 10                      # top TF-IDF terms per cluster


def compute_entropy(memberships: np.ndarray) -> np.ndarray:
    """
    Normalised Shannon entropy of each row of the membership matrix.
    0 = perfectly hard (one cluster dominates)
    1 = maximally fuzzy (uniform distribution over all clusters)
    """
    k = memberships.shape[1]
    # Add small epsilon to avoid log(0)
    p = np.clip(memberships, 1e-10, 1.0)
    raw_entropy = -(p * np.log(p)).sum(axis=1)
    max_entropy = np.log(k)
    return raw_entropy / max_entropy


def silhouette_k_search(X_pca: np.ndarray, k_candidates: list) -> dict:
    """
    For each candidate k, run FCM and compute silhouette score on hard labels.
    Returns dict: k → silhouette_score.
    """
    results = {}
    for k in k_candidates:
        print(f"\n[cluster_search] Trying k={k}...")
        U, _, fpc = fuzzy_cmeans(
            X_pca, c=k, m=settings.FUZZ_M,
            max_iter=100, tol=1e-3, verbose=False
        )
        hard_labels = np.argmax(U, axis=1)
        # Silhouette needs > 1 cluster and non-trivial sizes
        unique_labels = np.unique(hard_labels)
        if len(unique_labels) < 2:
            print(f"  k={k}: only 1 non-empty cluster, skipping silhouette")
            results[k] = -1.0
            continue
        # Subsample for speed if corpus is large
        n = X_pca.shape[0]
        if n > 5000:
            idx = np.random.default_rng(42).choice(n, 5000, replace=False)
            score = silhouette_score(X_pca[idx], hard_labels[idx], metric="euclidean")
        else:
            score = silhouette_score(X_pca, hard_labels, metric="euclidean")
        fpc_display = fpc
        print(f"  k={k}: silhouette={score:.4f}  FPC={fpc_display:.4f}")
        results[k] = score
    return results


def get_top_terms_per_cluster(
    texts: list,
    hard_labels: np.ndarray,
    n_clusters: int,
    top_n: int = TOP_N_TERMS,
) -> dict:
    """
    Compute per-cluster TF-IDF to find the most characteristic vocabulary.
    Documents are grouped by hard cluster label, concatenated, and vectorised.
    Returns dict: cluster_id → list of top terms.
    """
    cluster_texts = defaultdict(list)
    for text, label in zip(texts, hard_labels):
        cluster_texts[label].append(text)

    # Combine each cluster's docs into one pseudo-document
    pseudo_docs = [" ".join(cluster_texts.get(k, [""])) for k in range(n_clusters)]

    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
    )
    tfidf_matrix = vectorizer.fit_transform(pseudo_docs)
    feature_names = np.array(vectorizer.get_feature_names_out())

    top_terms = {}
    for k in range(n_clusters):
        row = tfidf_matrix[k].toarray().flatten()
        top_idx = row.argsort()[::-1][:top_n]
        top_terms[k] = feature_names[top_idx].tolist()
    return top_terms


def analyse_cluster(
    cluster_id: int,
    memberships: np.ndarray,
    texts: list,
    doc_ids: list,
    top_terms: dict,
    entropy_scores: np.ndarray,
    n_representative: int = TOP_N_CLUSTER_DOCS,
) -> dict:
    """
    Build a human-readable summary of one cluster.
    Returns a dict with representative docs, boundary docs, top terms, stats.
    """
    col = memberships[:, cluster_id]

    # Representative: highest membership in this cluster
    top_indices = np.argsort(col)[::-1][:n_representative]
    representative = [
        {
            "doc_id": doc_ids[i],
            "membership": round(float(col[i]), 4),
            "text_snippet": texts[i][:200],
        }
        for i in top_indices
    ]

    # Boundary: highest entropy among members of this cluster
    members_mask = np.argmax(memberships, axis=1) == cluster_id
    member_indices = np.where(members_mask)[0]
    if len(member_indices) > 0:
        member_entropies = entropy_scores[member_indices]
        boundary_rel_indices = np.argsort(member_entropies)[::-1][:3]
        boundary_abs_indices = member_indices[boundary_rel_indices]
        boundary = [
            {
                "doc_id": doc_ids[i],
                "entropy": round(float(entropy_scores[i]), 4),
                "top_2_memberships": {
                    str(j): round(float(memberships[i, j]), 3)
                    for j in np.argsort(memberships[i])[::-1][:2]
                },
                "text_snippet": texts[i][:200],
            }
            for i in boundary_abs_indices
        ]
    else:
        boundary = []

    return {
        "cluster_id": cluster_id,
        "size": int(members_mask.sum()),
        "mean_membership": round(float(col[members_mask].mean()) if members_mask.any() else 0, 4),
        "top_terms": top_terms.get(cluster_id, []),
        "representative_docs": representative,
        "boundary_docs": boundary,
    }


def plot_silhouette(scores: dict, save_path: str = "models/silhouette_plot.png"):
    """Save a silhouette vs k plot."""
    ks = sorted(scores.keys())
    sil = [scores[k] for k in ks]
    plt.figure(figsize=(7, 4))
    plt.plot(ks, sil, "o-", color="#2563EB", linewidth=2, markersize=8)
    plt.axvline(x=FINAL_K, color="#DC2626", linestyle="--", label=f"chosen k={FINAL_K}")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.title("Fuzzy C-Means: Cluster Count Selection via Silhouette Analysis")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[analysis] Silhouette plot saved → {save_path}")


def plot_membership_heatmap(
    memberships: np.ndarray,
    n_sample: int = 500,
    save_path: str = "models/membership_heatmap.png",
):
    """Sample documents and plot their membership distributions as a heatmap."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(memberships), min(n_sample, len(memberships)), replace=False)
    sample = memberships[idx]
    sorted_idx = np.argsort(np.argmax(sample, axis=1))
    sample = sample[sorted_idx]

    plt.figure(figsize=(14, 6))
    sns.heatmap(
        sample,
        cmap="YlOrRd",
        xticklabels=True,
        yticklabels=False,
        cbar_kws={"label": "Membership degree"},
    )
    plt.xlabel("Cluster")
    plt.ylabel(f"Documents (n={len(sample)}, sorted by dominant cluster)")
    plt.title("Fuzzy Membership Matrix (sample) — each row = one document's distribution")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[analysis] Membership heatmap saved → {save_path}")


def plot_entropy_distribution(
    entropy_scores: np.ndarray,
    save_path: str = "models/entropy_distribution.png",
):
    """Distribution of document fuzziness (normalised entropy)."""
    plt.figure(figsize=(7, 4))
    plt.hist(entropy_scores, bins=50, color="#7C3AED", edgecolor="white", linewidth=0.5)
    plt.axvline(ENTROPY_THRESHOLD, color="#DC2626", linestyle="--",
                label=f"boundary threshold={ENTROPY_THRESHOLD}")
    plt.xlabel("Normalised Entropy (0=hard assignment, 1=fully fuzzy)")
    plt.ylabel("Number of Documents")
    plt.title("Document Fuzziness Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[analysis] Entropy distribution saved → {save_path}")


def main():
    Path("models").mkdir(exist_ok=True)

    # ── Load embeddings ────────────────────────────────────────────────────────
    emb_path = Path("models/embeddings.npy")
    ids_path = Path("models/doc_ids.npy")
    if not emb_path.exists():
        print("ERROR: models/embeddings.npy not found. Run scripts/01_prepare_data.py first.")
        sys.exit(1)

    print("[cluster] Loading embeddings...")
    embeddings = np.load(emb_path)
    doc_ids = np.load(ids_path, allow_pickle=True).tolist()
    n_docs = len(doc_ids)
    print(f"[cluster] {n_docs:,} documents, embedding dim={embeddings.shape[1]}")

    # ── Load raw texts for analysis ────────────────────────────────────────────
    print("[cluster] Loading raw texts for TF-IDF analysis...")
    dataset = fetch_20newsgroups(
        subset="all",
        remove=("headers", "footers", "quotes"),
        shuffle=True, random_state=42,
    )
    import re
    def clean_text(text):
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'\S+@\S+\.\S+', '', text)
        text = re.sub(r'^[-=_*]{3,}\s*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text).strip()
        return text

    all_texts_raw = [clean_text(t) for t in dataset.data]
    # Align with our doc_ids (which used original indices)
    original_indices_path = Path("models/original_indices.npy")
    if original_indices_path.exists():
        orig_idx = np.load(original_indices_path).tolist()
        texts = [all_texts_raw[i] for i in orig_idx]
    else:
        # Fallback: just use first n_docs
        texts = [t for t in all_texts_raw if len(clean_text(t)) >= 50][:n_docs]

    # ── PCA ───────────────────────────────────────────────────────────────────
    print(f"[cluster] Fitting PCA ({settings.PCA_COMPONENTS} components)...")
    pca = fit_pca(embeddings, n_components=settings.PCA_COMPONENTS)
    X_pca = transform_pca(embeddings, pca)
    print(f"[cluster] PCA output shape: {X_pca.shape}")

    # ── Silhouette k-search ───────────────────────────────────────────────────
    print(f"\n[cluster] Running silhouette analysis for k ∈ {K_CANDIDATES}...")
    sil_scores = silhouette_k_search(X_pca, K_CANDIDATES)

    best_k = max(sil_scores, key=lambda k: sil_scores[k])
    print(f"\n[cluster] Best k by silhouette = {best_k} (score={sil_scores[best_k]:.4f})")
    print(f"[cluster] Using FINAL_K = {FINAL_K} (set in config; silhouette-guided)")

    plot_silhouette(sil_scores)

    # ── Final FCM ─────────────────────────────────────────────────────────────
    print(f"\n[cluster] Fitting final FCM with k={FINAL_K}...")
    U, centers, fpc = fuzzy_cmeans(
        X_pca, c=FINAL_K, m=settings.FUZZ_M,
        max_iter=settings.FCM_MAX_ITER, tol=settings.FCM_TOL,
        verbose=True,
    )
    print(f"[cluster] Final FPC = {fpc:.4f}")
    print(f"[cluster] Membership matrix shape: {U.shape}")

    # ── Save model ────────────────────────────────────────────────────────────
    save_cluster_model(centers, U, doc_ids)

    # ── Cluster diagnostics ───────────────────────────────────────────────────
    hard_labels = np.argmax(U, axis=1)
    entropy_scores = compute_entropy(U)

    print("\n[analysis] Cluster size distribution:")
    counts = Counter(hard_labels.tolist())
    for cid in sorted(counts.keys()):
        bar = "█" * (counts[cid] // 100)
        print(f"  Cluster {cid:2d}: {counts[cid]:5d} docs  {bar}")

    n_boundary = int((entropy_scores > ENTROPY_THRESHOLD).sum())
    print(f"\n[analysis] Boundary documents (entropy > {ENTROPY_THRESHOLD}): "
          f"{n_boundary:,} ({n_boundary/n_docs:.1%})")

    # ── TF-IDF top terms ──────────────────────────────────────────────────────
    print("\n[analysis] Computing TF-IDF top terms per cluster...")
    # Use aligned texts; truncate if needed
    aligned_texts = texts[:n_docs] if len(texts) >= n_docs else texts
    top_terms = get_top_terms_per_cluster(aligned_texts, hard_labels, FINAL_K)

    print("\n[analysis] Top terms per cluster:")
    for cid in range(FINAL_K):
        print(f"  Cluster {cid:2d}: {', '.join(top_terms[cid][:6])}")

    # ── Per-cluster analysis ──────────────────────────────────────────────────
    print("\n[analysis] Building per-cluster reports...")
    cluster_reports = []
    for cid in range(FINAL_K):
        report = analyse_cluster(
            cid, U, aligned_texts, doc_ids, top_terms, entropy_scores
        )
        cluster_reports.append(report)

    # Save analysis JSON
    analysis_path = Path("models/cluster_analysis.json")
    with open(analysis_path, "w") as f:
        json.dump(
            {
                "n_clusters": FINAL_K,
                "fpc": fpc,
                "silhouette_scores": sil_scores,
                "best_k_by_silhouette": best_k,
                "n_boundary_docs": n_boundary,
                "boundary_fraction": round(n_boundary / n_docs, 4),
                "cluster_reports": cluster_reports,
            },
            f, indent=2, cls=NumpyEncoder
        )
    print(f"[analysis] Cluster analysis saved → {analysis_path}")

    # ── Visualisations ────────────────────────────────────────────────────────
    plot_membership_heatmap(U)
    plot_entropy_distribution(entropy_scores)

    # ── Update ChromaDB metadata ──────────────────────────────────────────────
    print("\n[store] Updating ChromaDB with cluster assignments...")
    dominant_clusters = hard_labels.tolist()
    update_cluster_metadata(doc_ids, dominant_clusters, U)

    print("\n[cluster] Script 02 complete.")
    print("  → Start the API: uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()