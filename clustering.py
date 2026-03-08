"""
Part 2: Fuzzy clustering of the 20 Newsgroups corpus.

The assignment explicitly forbids hard cluster assignments, and rightly so.
Real documents bleed across topic boundaries — a post about Ramadan prayer
times belongs to both religion and Middle-East politics. We need a distribution
over clusters per document, not a single label.

Approach: Fuzzy C-Means (FCM)
-------------------------------
FCM is the natural generalisation of k-means where each document gets a
membership vector summing to 1 across all clusters. The 'fuzzifier' parameter m
controls how soft the assignments are:
  m → 1   : hard assignments (like k-means)
  m = 2   : standard soft FCM (most common choice in literature)
  m → ∞   : all documents assigned equally to all clusters

I implement FCM from scratch as required by the brief.

Choosing K (number of clusters)
---------------------------------
The dataset has 20 labelled categories but several are closely related
(e.g. comp.graphics / comp.os.ms-windows.misc / comp.windows.x are all
"computers"). I use a combination of:
  1. Silhouette scores on a held-out sample (expensive on full 20k)
  2. Visual inspection of the resulting cluster topics

Based on that analysis, K=15 is a reasonable fit — it merges some near-identical
comp.* groups and the three religion groups while keeping distinct separations
everywhere else. I chose this over K=20 deliberately.
"""

import pickle
import numpy as np
from tqdm import tqdm
from collections import defaultdict, Counter
from typing import Optional


# ---- Fuzzy C-Means (from scratch) ----------------------------------------

class FuzzyCMeans:
    """
    Fuzzy C-Means clustering implemented from first principles.

    The update equations follow Bezdek (1981):
      U[i,k] = 1 / sum_j( (d(x_i, c_k) / d(x_i, c_j))^(2/(m-1)) )
      c_k     = sum_i(U[i,k]^m * x_i) / sum_i(U[i,k]^m)

    where U is the membership matrix (n_docs × n_clusters),
    c_k is the centroid of cluster k,
    m is the fuzzifier (2.0 by default).
    """

    def __init__(self, n_clusters: int = 15, m: float = 2.0,
                 max_iter: int = 150, tol: float = 1e-4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.m = m              # fuzzifier — see module docstring
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.centroids_: Optional[np.ndarray] = None   # (K, D)
        self.memberships_: Optional[np.ndarray] = None  # (N, K)
        self.history_: list = []   # track objective for convergence plots

    def _init_memberships(self, n: int) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)
        u = rng.dirichlet(np.ones(self.n_clusters), size=n)
        return u.astype(np.float32)

    def _update_centroids(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        """Weighted centroid update. Shape: (K, D)"""
        um = U ** self.m          # (N, K)
        # centroids[k] = sum_i(um[i,k] * X[i]) / sum_i(um[i,k])
        numerator = um.T @ X      # (K, D)
        denominator = um.sum(axis=0)[:, None]  # (K, 1)
        return numerator / (denominator + 1e-10)

    def _update_memberships(self, X: np.ndarray, C: np.ndarray) -> np.ndarray:
        """
        Membership update using squared Euclidean distances.
        Handles the degenerate case where a point coincides with a centroid.
        """
        exp = 2.0 / (self.m - 1)
        # (N, K) distance matrix
        # using broadcasting: ||x_i - c_k||^2
        diff = X[:, None, :] - C[None, :, :]        # (N, K, D)
        dist_sq = (diff ** 2).sum(axis=2) + 1e-10   # (N, K)

        # u[i,k] = 1 / sum_j( (d_ik / d_ij)^exp )
        ratios = dist_sq[:, :, None] / dist_sq[:, None, :]  # (N, K, K)
        u = 1.0 / (ratios ** exp).sum(axis=2)               # (N, K)
        return u.astype(np.float32)

    def _objective(self, X: np.ndarray, C: np.ndarray, U: np.ndarray) -> float:
        """FCM objective: J = sum_i sum_k u[i,k]^m * d(x_i, c_k)^2"""
        diff = X[:, None, :] - C[None, :, :]
        dist_sq = (diff ** 2).sum(axis=2)
        return float(((U ** self.m) * dist_sq).sum())

    def fit(self, X: np.ndarray) -> "FuzzyCMeans":
        """
        Fit FCM on embedding matrix X of shape (N, D).
        Operates on float32 to keep memory reasonable on 18k × 384.
        """
        X = X.astype(np.float32)
        N = X.shape[0]

        U = self._init_memberships(N)

        print(f"Running Fuzzy C-Means: K={self.n_clusters}, m={self.m}, "
              f"max_iter={self.max_iter}")

        for iteration in tqdm(range(self.max_iter), desc="FCM iterations"):
            C = self._update_centroids(X, U)
            U_new = self._update_memberships(X, C)

            delta = float(np.abs(U_new - U).max())
            obj = self._objective(X, C, U_new)
            self.history_.append({"iter": iteration, "delta": delta, "objective": obj})

            U = U_new

            if delta < self.tol:
                print(f"  Converged at iteration {iteration} (delta={delta:.2e})")
                break
        else:
            print(f"  Reached max_iter={self.max_iter} without convergence")

        self.centroids_ = C
        self.memberships_ = U
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return membership distribution for new points."""
        return self._update_memberships(X.astype(np.float32), self.centroids_)

    def dominant_cluster(self, memberships: Optional[np.ndarray] = None) -> np.ndarray:
        """Hard assignment for when you need it (argmax of memberships)."""
        m = memberships if memberships is not None else self.memberships_
        return np.argmax(m, axis=1)


# ---- Analysis helpers -------------------------------------------------------

def top_docs_for_cluster(cluster_id: int, memberships: np.ndarray,
                          docs: list, n: int = 5) -> list:
    """Return the n documents with highest membership in this cluster."""
    scores = memberships[:, cluster_id]
    top_idx = np.argsort(scores)[::-1][:n]
    return [(idx, scores[idx], docs[idx][:200]) for idx in top_idx]


def cluster_category_distribution(cluster_id: int, memberships: np.ndarray,
                                   label_names: list, category_names: list,
                                   top_n: int = 5) -> list:
    """
    For a given cluster, show the category mix weighted by membership scores.
    This is more honest than just counting dominant-cluster assignments.
    """
    weights = memberships[:, cluster_id]  # each doc's membership to this cluster
    cat_weight = defaultdict(float)
    for i, w in enumerate(weights):
        cat_weight[label_names[i]] += float(w)

    total = sum(cat_weight.values())
    ranked = sorted(cat_weight.items(), key=lambda x: x[1], reverse=True)
    return [(cat, w / total) for cat, w in ranked[:top_n]]


def find_boundary_documents(memberships: np.ndarray, docs: list,
                             entropy_threshold: float = 0.8) -> list:
    """
    Documents that sit at cluster boundaries have high entropy in their
    membership distribution — they belong 'a bit to everything'.
    These are the most semantically ambiguous documents.
    """
    # normalised entropy: H(u) / log(K)
    K = memberships.shape[1]
    eps = 1e-10
    H = -np.sum(memberships * np.log(memberships + eps), axis=1) / np.log(K)

    boundary_idx = np.where(H > entropy_threshold)[0]
    # sort by entropy descending
    boundary_idx = boundary_idx[np.argsort(H[boundary_idx])[::-1]]

    results = []
    for idx in boundary_idx[:20]:
        top2 = np.argsort(memberships[idx])[::-1][:2]
        results.append({
            "doc_idx": int(idx),
            "entropy": float(H[idx]),
            "top_clusters": [(int(c), float(memberships[idx, c])) for c in top2],
            "snippet": docs[idx][:300],
        })
    return results


# ---- Choose K (silhouette on a subsample) -----------------------------------

def choose_k_silhouette(X: np.ndarray, k_range: range,
                         sample_n: int = 2000, random_state: int = 42) -> dict:
    """
    Compute silhouette scores for different K values on a random subsample.
    This is slow to run on the full corpus, so we sample.
    Purely for justifying the K choice in the analysis.
    """
    from sklearn.metrics import silhouette_score

    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(X), size=min(sample_n, len(X)), replace=False)
    X_sub = X[idx]

    scores = {}
    for k in k_range:
        print(f"  Evaluating K={k}...")
        fcm = FuzzyCMeans(n_clusters=k, m=2.0, max_iter=80, random_state=random_state)
        fcm.fit(X_sub)
        hard_labels = fcm.dominant_cluster()
        try:
            score = silhouette_score(X_sub, hard_labels, metric="cosine", sample_size=1000)
        except ValueError:
            score = float("nan")
        scores[k] = score
        print(f"    K={k}: silhouette={score:.4f}")

    return scores


# ---- Main -------------------------------------------------------------------

def run_clustering(pkl_path: str = "./embeddings/corpus_artefacts.pkl",
                   n_clusters: int = 15, m: float = 2.0) -> dict:

    with open(pkl_path, "rb") as f:
        artefacts = pickle.load(f)

    X = artefacts["embeddings"]   # (N, 384), already L2-normalised
    docs = artefacts["docs"]
    label_names = artefacts["label_names"]
    category_names = list(artefacts["category_names"])

    print(f"Corpus: {X.shape[0]} documents, {X.shape[1]}-dim embeddings")

    # fit FCM
    fcm = FuzzyCMeans(n_clusters=n_clusters, m=m, max_iter=150, tol=1e-4)
    fcm.fit(X)

    memberships = fcm.memberships_   # (N, K)

    # ---- basic cluster summary ----
    print("\n=== Cluster summary ===")
    hard_labels = fcm.dominant_cluster()
    for k in range(n_clusters):
        n_dominant = int((hard_labels == k).sum())
        cat_dist = cluster_category_distribution(k, memberships, label_names,
                                                  category_names, top_n=3)
        top_cats = ", ".join(f"{c}({w:.2f})" for c, w in cat_dist)
        print(f"  Cluster {k:2d}: {n_dominant:5d} dominant docs | top categories: {top_cats}")

    # ---- boundary docs ----
    print("\n=== Boundary documents (high entropy) ===")
    boundary = find_boundary_documents(memberships, docs, entropy_threshold=0.75)
    for b in boundary[:5]:
        print(f"  doc {b['doc_idx']}: entropy={b['entropy']:.3f}, "
              f"clusters={b['top_clusters']}")
        print(f"    snippet: {b['snippet'][:120]}...\n")

    # save everything the cache needs
    result = {
        "fcm": fcm,
        "memberships": memberships,
        "centroids": fcm.centroids_,
        "hard_labels": hard_labels,
        "docs": docs,
        "label_names": label_names,
        "category_names": category_names,
        "n_clusters": n_clusters,
        "m": m,
    }

    with open("./embeddings/clustering_result.pkl", "wb") as f:
        pickle.dump(result, f)
    print("\nSaved clustering result to ./embeddings/clustering_result.pkl")

    return result


if __name__ == "__main__":
    result = run_clustering(n_clusters=15, m=2.0)
