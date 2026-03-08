"""
vector_store.py — a minimal vector store built on numpy.

Why not ChromaDB?
-----------------
ChromaDB is a solid choice in production, but it requires compiling a C++
extension (hnswlib) which is painful on Windows without build tools. For a
corpus of ~18k documents at 384 dimensions, a numpy flat index is perfectly
fast — a single matrix multiply over the whole corpus takes ~5ms on CPU.
At 1M+ documents you'd want an approximate nearest neighbour index (HNSW,
FAISS, etc.), but that's not this problem.

Storage layout
--------------
Everything is saved to a single .npz file (compressed numpy archive):
  - embeddings : float32 (N, D)
  - labels     : int32   (N,)  — numeric category id
  - doc_ids    : int32   (N,)  — original index in cleaned corpus

Texts are stored separately in a pickle (numpy can't store variable-length
strings efficiently in .npz).
"""

import pickle
import numpy as np
from pathlib import Path
from typing import Optional


class NumpyVectorStore:
    """
    Flat cosine-similarity vector store backed by a numpy matrix.

    All embeddings are assumed to be L2-normalised at insertion time,
    so cosine similarity = dot product. The query method does a single
    matrix multiply: (1, D) @ (D, N) → (1, N), then argsorts.

    This is O(N) per query but N=18k and D=384 is ~27M multiplications —
    numpy does that in a few milliseconds on any modern CPU.
    """

    def __init__(self):
        self._embeddings: Optional[np.ndarray] = None   # (N, D) float32
        self._labels: Optional[np.ndarray] = None       # (N,)  int32
        self._label_names: list[str] = []
        self._docs: list[str] = []
        self._doc_ids: Optional[np.ndarray] = None      # (N,)  int32

    # ---- build / persist --------------------------------------------------

    def build(self, embeddings: np.ndarray, docs: list[str],
              labels: np.ndarray, label_names: list[str]) -> None:
        """Load data into memory. Embeddings must already be L2-normalised."""
        assert embeddings.shape[0] == len(docs) == len(labels), \
            "embeddings, docs, and labels must have the same length"

        self._embeddings = embeddings.astype(np.float32)
        self._docs = docs
        self._labels = labels.astype(np.int32)
        self._label_names = label_names
        self._doc_ids = np.arange(len(docs), dtype=np.int32)
        print(f"VectorStore built: {len(docs)} docs, {embeddings.shape[1]}-dim embeddings")

    def save(self, path: str = "./embeddings/vector_store.npz",
             texts_path: str = "./embeddings/texts.pkl") -> None:
        """Persist to disk. Texts go to a separate pickle (variable-length strings)."""
        np.savez_compressed(
            path,
            embeddings=self._embeddings,
            labels=self._labels,
            doc_ids=self._doc_ids,
        )
        with open(texts_path, "wb") as f:
            pickle.dump({
                "docs": self._docs,
                "label_names": self._label_names,
            }, f)
        print(f"Saved vector store to {path} and texts to {texts_path}")

    def load(self, path: str = "./embeddings/vector_store.npz",
             texts_path: str = "./embeddings/texts.pkl") -> None:
        """Load from disk."""
        data = np.load(path)
        self._embeddings = data["embeddings"]
        self._labels = data["labels"]
        self._doc_ids = data["doc_ids"]

        with open(texts_path, "rb") as f:
            texts = pickle.load(f)
        self._docs = texts["docs"]
        self._label_names = texts["label_names"]
        print(f"Loaded vector store: {len(self._docs)} docs")

    # ---- query ------------------------------------------------------------

    def query(self, embedding: np.ndarray, top_k: int = 5,
              label_filter: Optional[int] = None) -> list[dict]:
        """
        Find the top_k most similar documents to the query embedding.

        label_filter: if set, restrict search to documents with this label.
        Returns a list of dicts: {text, category, similarity, doc_id}
        """
        q = embedding.astype(np.float32)

        if label_filter is not None:
            mask = self._labels == label_filter
            embs = self._embeddings[mask]
            orig_idx = np.where(mask)[0]
        else:
            embs = self._embeddings
            orig_idx = self._doc_ids

        if len(embs) == 0:
            return []

        # cosine similarity = dot product (embeddings are L2-normalised)
        sims = embs @ q   # (N,)

        # top_k indices (argsort ascending, take last top_k, reverse)
        k = min(top_k, len(sims))
        top_local = np.argpartition(sims, -k)[-k:]
        top_local = top_local[np.argsort(sims[top_local])[::-1]]

        results = []
        for local_idx in top_local:
            global_idx = int(orig_idx[local_idx])
            results.append({
                "text": self._docs[global_idx][:500],
                "category": self._label_names[global_idx],
                "similarity": round(float(sims[local_idx]), 4),
                "doc_id": global_idx,
            })
        return results

    @property
    def size(self) -> int:
        return len(self._docs) if self._docs else 0
