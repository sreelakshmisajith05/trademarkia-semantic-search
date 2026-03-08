"""
Query engine: ties together embeddings, numpy vector store, FCM clusters, and cache.
"""

import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from cache.semantic_cache import SemanticCache
from vector_store import NumpyVectorStore


class QueryEngine:
    def __init__(
        self,
        store_path: str = "./embeddings/vector_store.npz",
        texts_path: str = "./embeddings/texts.pkl",
        clustering_path: str = "./embeddings/clustering_result.pkl",
        cache_threshold: float = 0.88,
    ):
        print("Loading embedding model...")
        self._model = SentenceTransformer("all-MiniLM-L6-v2")

        print("Loading vector store...")
        self._store = NumpyVectorStore()
        self._store.load(path=store_path, texts_path=texts_path)

        print("Loading FCM clustering artefacts...")
        import sys
        import clustering as clustering_module
        sys.modules['__main__'].FuzzyCMeans = clustering_module.FuzzyCMeans

        with open(clustering_path, "rb") as f:
            clustering = pickle.load(f)

        self._centroids: np.ndarray = clustering["centroids"].astype(np.float32)
        self._n_clusters: int = clustering["n_clusters"]

        print(f"Initialising semantic cache (threshold={cache_threshold})...")
        self.cache = SemanticCache(
            threshold=cache_threshold,
            n_clusters=self._n_clusters,
        )
        print("QueryEngine ready.")

    def query(self, text: str, top_k: int = 5) -> dict:
        emb = self._embed(text)
        cluster = self._assign_cluster(emb)

        hit = self.cache.lookup(emb, cluster)
        if hit is not None:
            entry, sim = hit
            return {
                "query": text,
                "cache_hit": True,
                "matched_query": entry.query,
                "similarity_score": round(sim, 4),
                "result": entry.result,
                "dominant_cluster": cluster,
            }

        result = self._store.query(emb, top_k=top_k)
        self.cache.store(text, emb, cluster, result)

        return {
            "query": text,
            "cache_hit": False,
            "matched_query": None,
            "similarity_score": None,
            "result": result,
            "dominant_cluster": cluster,
        }

    def set_threshold(self, threshold: float) -> None:
        self.cache.threshold = threshold

    def _embed(self, text: str) -> np.ndarray:
        vec = self._model.encode([text], normalize_embeddings=True)[0]
        return np.array(vec, dtype=np.float32)

    def _assign_cluster(self, emb: np.ndarray) -> int:
        sims = self._centroids @ emb
        return int(np.argmax(sims))