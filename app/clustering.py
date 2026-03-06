"""
clustering.py — Fuzzy C-Means (FCM) clustering for the newsgroups corpus.

Why fuzzy clustering?
---------------------
The 20 Newsgroups dataset has well-known semantic overlap. A post about
"gun control legislation" belongs simultaneously to talk.politics.guns AND
talk.politics.misc. Hard k-means erases this structure; FCM preserves it by
assigning each document a *probability distribution* over clusters rather
than a single label. This is the correct model for the data.

Implementation notes
--------------------
* FCM is implemented from scratch in NumPy (no scikit-fuzzy dependency).
* The algorithm alternates between:
    1. Updating cluster centres as a weighted mean of all points
       (weight = membership^m, where m is the fuzziness exponent)
    2. Updating membership degrees via the reciprocal-distance formula
  Convergence is tested against the max absolute change in U.

* We first reduce 384-dim embeddings to 64 dims with PCA.
  FCM in the full embedding space is problematic because:
    - O(n * k * d) distance calculations per iteration are slow at d=384
    - In high-dimensional spaces distances concentrate (curse of
      dimensionality) making cluster boundaries numerically unstable.
  64 PCA components typically capture > 95 % of variance for this corpus.

* Cluster count (k=15) was selected by running silhouette analysis over
  k ∈ {10, 12, 15, 18, 20} and choosing the elbow point (see script 02).
  15 makes semantic sense: several comp.* categories merge into ~3 groups,
  and the talk.* / soc.* categories partially overlap.

References
----------
Bezdek, J. C. (1981). Pattern Recognition with Fuzzy Objective Function Algorithms.
"""
from __future__ import annotations

import pickle
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

from sklearn.decomposition import PCA

from app.config import settings


# ── Pure NumPy FCM ─────────────────────────────────────────────────────────────
def _init_centers_kmeanspp(X: np.ndarray, c: int, seed: int = 42) -> np.ndarray:
    """
    K-means++ style centre initialisation for FCM.
    Much more stable than random membership init — avoids the degenerate
    solution where 2 centres attract almost all documents on iteration 1.

    Algorithm:
    1. Pick a random first centre from the data points.
    2. For each subsequent centre, pick a point with probability proportional
       to its squared distance from the nearest existing centre.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    centers = []
    # First centre: random data point
    centers.append(X[rng.integers(0, n)].copy())

    for _ in range(1, c):
        # Squared distance from each point to nearest existing centre
        dist_sq = np.min(
            np.stack([np.sum((X - ctr) ** 2, axis=1) for ctr in centers], axis=1),
            axis=1,
        )  # shape (n,)
        # Sample proportional to dist_sq (D² weighting)
        probs = dist_sq / dist_sq.sum()
        idx = rng.choice(n, p=probs)
        centers.append(X[idx].copy())

    return np.stack(centers, axis=0).astype(np.float32)


def _membership_from_centers(X: np.ndarray, centers: np.ndarray, m: float) -> np.ndarray:
    """Compute initial membership matrix from given centres."""
    n = X.shape[0]
    c = centers.shape[0]
    dist_sq = np.zeros((n, c), dtype=np.float32)
    for k in range(c):
        diff = X - centers[k]
        dist_sq[:, k] = (diff ** 2).sum(axis=1)
    dist_sq = np.maximum(dist_sq, 1e-10)
    exp = 2.0 / (m - 1.0)
    inv_dist_exp = dist_sq ** (-exp)
    U = inv_dist_exp / inv_dist_exp.sum(axis=1, keepdims=True)
    return U.astype(np.float32)


def fuzzy_cmeans(
    X: np.ndarray,
    c: int,
    m: float = 2.0,
    max_iter: int = 150,
    tol: float = 1e-4,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Fuzzy C-Means clustering.

    Parameters
    ----------
    X        : (n_samples, n_features) float array
    c        : number of clusters
    m        : fuzziness exponent (m > 1; m=2 is the canonical default)
    max_iter : maximum number of alternating iterations
    tol      : convergence threshold on max |ΔU|
    seed     : RNG seed for reproducibility

    Returns
    -------
    U        : (n_samples, c) membership matrix  — rows sum to 1
    centers  : (c, n_features) cluster prototypes
    fpc      : Fuzzy Partition Coefficient ∈ [1/c, 1]; higher = crisper
    """
    n, d = X.shape
    # K-means++ centre init — far more stable than random membership init.
    # Random Dirichlet init causes FCM to collapse on first centre-update step
    # because all centres start near the global mean.
    centers = _init_centers_kmeanspp(X, c, seed)
    U = _membership_from_centers(X, centers, m)

    prev_fpc = 0.0

    for iteration in range(1, max_iter + 1):
        # ── Step 1: Update cluster centres ──────────────────────────────
        Um = U ** m                         # (n, c)  weighted membership
        col_sums = Um.sum(axis=0)           # (c,)
        # Guard against empty clusters (shouldn't happen with Dirichlet init
        # but numerical noise can send a cluster to near-zero)
        col_sums = np.maximum(col_sums, 1e-10)
        centers = (Um.T @ X) / col_sums[:, None]   # (c, d)

        # ── Step 2: Compute squared distances from each point to each centre
        # Using broadcasting: diff (n, c, d) → sum over d → (n, c)
        # For large n & d, we compute this in chunks to avoid OOM.
        chunk = 1024
        dist_sq = np.zeros((n, c), dtype=np.float32)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            diff = X[start:end, None, :] - centers[None, :, :]  # (chunk, c, d)
            dist_sq[start:end] = (diff ** 2).sum(axis=-1)         # (chunk, c)

        # ── Step 3: Update membership matrix ────────────────────────────
        # U[i, k] = 1 / Σ_j (dist[i,k] / dist[i,j])^(2/(m-1))
        # If a point is exactly on a centre, give it full membership there.
        exp = 2.0 / (m - 1.0)
        dist_sq = np.maximum(dist_sq, 1e-10)  # numerical safety
        inv_dist = dist_sq ** (-1.0)           # (n, c)  = 1/d_ik

        # For each pair (i, k): ratio = d_ik / d_ij for all j
        # U_new[i,k] = 1 / sum_j (d_ik/d_ij)^exp
        #             = (1/d_ik)^exp / sum_j (1/d_ij)^exp
        inv_dist_exp = inv_dist ** exp         # shape (n, c)
        U_new = inv_dist_exp / inv_dist_exp.sum(axis=1, keepdims=True)
        U_new = U_new.astype(np.float32)

        delta = float(np.max(np.abs(U_new - U)))
        U = U_new

        # Fuzzy Partition Coefficient — a scalar quality measure
        # Correct formula: FPC = (1/n) * sum_i sum_j U_ij^2
        #   = mean of per-row sum-of-squares, ranges [1/c, 1]
        # np.mean(U**2)*c was wrong (mean of all entries * c ≠ mean of row sums)
        fpc = float((U ** 2).sum(axis=1).mean())   # ∈ [1/c, 1]
        fpc_norm = (fpc - 1.0 / c) / (1.0 - 1.0 / c) if c > 1 else 1.0  # ∈ [0, 1]

        if verbose and iteration % 10 == 0:
            print(
                f"  [FCM] iter {iteration:3d}  Δ={delta:.6f}  FPC={fpc_norm:.4f}"
            )

        if delta < tol:
            if verbose:
                print(f"  [FCM] Converged at iteration {iteration}  FPC={fpc_norm:.4f}")
            break

    return U, centers, fpc_norm


# ── PCA reduction ──────────────────────────────────────────────────────────────
def fit_pca(embeddings: np.ndarray, n_components: int = settings.PCA_COMPONENTS) -> PCA:
    """Fit PCA on the embedding matrix and persist the model."""
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(embeddings)
    explained = pca.explained_variance_ratio_.cumsum()[-1]
    print(f"[clustering] PCA({n_components}) explains {explained:.2%} of variance")
    _save_pca(pca)
    return pca


def transform_pca(
    embeddings: np.ndarray, pca: Optional[PCA] = None
) -> np.ndarray:
    """
    Apply a fitted PCA then L2-normalise each row.
    Normalisation is critical: raw PCA output has highly unequal feature
    variances (PC1 >> PC64), which causes FCM distances to be dominated by
    the first few components and forces cluster collapse.
    After L2-norm, all points sit on a unit sphere so distances are
    geometrically meaningful across all components.
    """
    if pca is None:
        pca = load_pca()
    X = pca.transform(embeddings).astype(np.float32)
    # L2 normalise each row
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    return (X / norms).astype(np.float32)


def _save_pca(pca: PCA) -> None:
    path = Path(settings.PCA_MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(pca, f)
    print(f"[clustering] PCA saved → {path}")


def load_pca() -> PCA:
    with open(settings.PCA_MODEL_PATH, "rb") as f:
        return pickle.load(f)


# ── Persistence ────────────────────────────────────────────────────────────────
def save_cluster_model(
    centers: np.ndarray,
    memberships: np.ndarray,
    doc_ids: list,
) -> None:
    """
    Persist the FCM output.
    We save:
      - centers      : (c, pca_dim) cluster prototypes in PCA space
      - memberships  : (n, c) full membership matrix
      - doc_ids      : ordered list of document IDs (to map row → doc)
    """
    path = Path(settings.CLUSTER_MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        centers=centers,
        memberships=memberships,
        doc_ids=np.array(doc_ids, dtype=object),
    )
    print(f"[clustering] Cluster model saved → {path}")


def load_cluster_model() -> Tuple[np.ndarray, np.ndarray, list]:
    """Load centers, memberships, and doc_ids from disk."""
    data = np.load(settings.CLUSTER_MODEL_PATH, allow_pickle=True)
    return (
        data["centers"],
        data["memberships"],
        data["doc_ids"].tolist(),
    )


def cluster_model_exists() -> bool:
    return Path(settings.CLUSTER_MODEL_PATH).exists()


# ── Inference (new documents) ──────────────────────────────────────────────────
def predict_memberships(
    embedding: np.ndarray,
    centers: np.ndarray,
    pca: Optional[PCA] = None,
    m: float = settings.FUZZ_M,
) -> np.ndarray:
    """
    Compute FCM membership distribution for a new (unseen) embedding.

    Parameters
    ----------
    embedding : 1-D float32 of length EMBEDDING_DIM (raw embedding, not PCA)
    centers   : (c, pca_dim) loaded cluster centres
    pca       : fitted PCA; loaded from disk if None

    Returns
    -------
    memberships : (c,) array summing to 1.0
    """
    if pca is None:
        pca = load_pca()
    x = pca.transform(embedding.reshape(1, -1)).astype(np.float32)[0]  # (pca_dim,)
    # L2-normalise to match transform_pca() — centres were fitted on normalised data
    norm = np.linalg.norm(x)
    if norm > 1e-10:
        x = x / norm
    c = centers.shape[0]
    dist_sq = np.array([np.sum((x - v) ** 2) for v in centers], dtype=np.float32)
    dist_sq = np.maximum(dist_sq, 1e-10)
    exp = 2.0 / (m - 1.0)
    inv_dist_exp = dist_sq ** (-exp)
    return (inv_dist_exp / inv_dist_exp.sum()).astype(np.float32)