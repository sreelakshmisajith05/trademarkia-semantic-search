"""
Part 3: Semantic Cache — built from scratch, no Redis/Memcached.

The problem with a traditional exact-match cache is obvious: "what is python?"
and "tell me about python programming" are the same query semantically.

Design
------
The cache stores (embedding, result) pairs. Lookup is a nearest-neighbour
search over cached embeddings. If the closest cached embedding exceeds a
similarity threshold θ, we return the cached result (hit); otherwise we
compute fresh and store (miss).

The key design decision is θ:
  θ → 0.0 : almost every query hits (cache becomes useless, always wrong)
  θ → 1.0 : only exact duplicates hit (cache becomes useless, never hits)
  sweet spot ~0.85–0.92: similar queries reuse results while dissimilar ones
                          don't bleed into each other

Cluster-Accelerated Lookup
---------------------------
As the cache grows, brute-force cosine search over all entries becomes slow.
The cluster structure from Part 2 does real work here: instead of searching
the whole cache, we only search entries that share the query's dominant cluster.
This gives roughly K× speedup when the cache is large and clusters are balanced.

Each cache entry stores:
  - the query text
  - its embedding (numpy array)
  - its dominant cluster (int)
  - the result
  - timestamp

I use a plain Python dict with cluster_id → list[entry] for O(1) cluster
routing, and numpy for the actual cosine arithmetic.
"""

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Any


@dataclass
class CacheEntry:
    query: str
    embedding: np.ndarray      # shape (D,), L2-normalised
    dominant_cluster: int
    result: Any
    timestamp: float = field(default_factory=time.time)


class SemanticCache:
    """
    Cluster-routed semantic cache backed by pure Python data structures.

    Parameters
    ----------
    threshold : float
        Cosine similarity above which a query is considered a cache hit.
        This is the single most important tunable in the system.
        See module docstring for the tradeoff.
    n_clusters : int
        Must match the FCM model used to assign dominant clusters.
    """

    def __init__(self, threshold: float = 0.88, n_clusters: int = 15):
        self.threshold = threshold
        self.n_clusters = n_clusters

        # cluster_id → list of CacheEntry
        # This is the core data structure: fast cluster-filtered lookup
        self._buckets: dict[int, list[CacheEntry]] = {
            k: [] for k in range(n_clusters)
        }

        # stats
        self._hit_count = 0
        self._miss_count = 0

    # ---- public API --------------------------------------------------------

    def lookup(self, query_emb: np.ndarray,
               dominant_cluster: int) -> Optional[tuple[CacheEntry, float]]:
        """
        Search the cache for a similar query.

        Only searches within the same dominant cluster (the speedup).
        Falls back to a full scan if the bucket is empty — this is cheap
        at small cache sizes and avoids misses caused by cluster boundary effects.

        Returns (entry, similarity) if hit, else None.
        """
        bucket = self._buckets[dominant_cluster]

        # if this cluster bucket is empty, do a global scan
        # (covers the cold-start case and cluster-boundary queries)
        if not bucket:
            candidates = [e for entries in self._buckets.values() for e in entries]
        else:
            candidates = bucket

        if not candidates:
            self._miss_count += 1
            return None

        best_entry, best_sim = self._nearest(query_emb, candidates)

        if best_sim >= self.threshold:
            self._hit_count += 1
            return best_entry, best_sim
        else:
            self._miss_count += 1
            return None

    def store(self, query: str, embedding: np.ndarray,
              dominant_cluster: int, result: Any) -> None:
        """Add a new entry to the cache."""
        entry = CacheEntry(
            query=query,
            embedding=embedding.astype(np.float32),
            dominant_cluster=dominant_cluster,
            result=result,
        )
        self._buckets[dominant_cluster].append(entry)

    def flush(self) -> None:
        """Clear all entries and reset stats."""
        for k in self._buckets:
            self._buckets[k] = []
        self._hit_count = 0
        self._miss_count = 0

    @property
    def stats(self) -> dict:
        total = self._hit_count + self._miss_count
        return {
            "total_entries": sum(len(v) for v in self._buckets.values()),
            "hit_count": self._hit_count,
            "miss_count": self._miss_count,
            "hit_rate": self._hit_count / total if total > 0 else 0.0,
            "threshold": self.threshold,
        }

    # ---- internals ---------------------------------------------------------

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        """
        Cosine similarity between two L2-normalised vectors.
        Since both embeddings are already normalised at ingestion time,
        this reduces to a dot product — fast and numerically clean.
        """
        return float(np.dot(a, b))

    def _nearest(self, query_emb: np.ndarray,
                 candidates: list[CacheEntry]) -> tuple[CacheEntry, float]:
        """Brute-force nearest neighbour within a candidate list."""
        best_entry = None
        best_sim = -1.0
        q = query_emb.astype(np.float32)

        for entry in candidates:
            sim = self._cosine_sim(q, entry.embedding)
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        return best_entry, best_sim

    # ---- threshold explorer -----------------------------------------------

    def explore_threshold(self, test_pairs: list[tuple[str, str, float]],
                          thresholds: list[float]) -> dict:
        """
        Given a list of (query_a, query_b, expected_hit: 0/1) pairs,
        compute precision/recall/F1 for each threshold value.

        This is the principled way to choose θ — not just vibes.
        """
        results = {}
        for θ in thresholds:
            tp = fp = tn = fn = 0
            for qa_emb, qb_emb, expected in test_pairs:
                sim = self._cosine_sim(
                    np.array(qa_emb), np.array(qb_emb)
                )
                predicted_hit = sim >= θ
                if predicted_hit and expected == 1:
                    tp += 1
                elif predicted_hit and expected == 0:
                    fp += 1
                elif not predicted_hit and expected == 0:
                    tn += 1
                else:
                    fn += 1
            precision = tp / (tp + fp + 1e-10)
            recall = tp / (tp + fn + 1e-10)
            f1 = 2 * precision * recall / (precision + recall + 1e-10)
            results[θ] = {"precision": precision, "recall": recall,
                          "f1": f1, "tp": tp, "fp": fp, "tn": tn, "fn": fn}
        return results
