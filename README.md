# Trademarkia AI/ML Engineer Task — Semantic Search over 20 Newsgroups

![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![Numpy](https://img.shields.io/badge/Numpy-Vector%20Search-orange)
![ML](https://img.shields.io/badge/Machine%20Learning-Semantic%20Search-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## What this does

A semantic search engine over the 20 Newsgroups dataset using sentence embeddings, fuzzy clustering, and a cluster-routed semantic cache.
(https://archive.ics.uci.edu/dataset/113/twenty+newsgroups). 
Three core parts:

1. **Embedding + vector store** — cleans the corpus, embeds with `all-MiniLM-L6-v2`, persists in a pure numpy flat index
2. **Fuzzy clustering** — Fuzzy C-Means (FCM) implemented from scratch, assigns each document a *distribution* over 15 clusters
3. **Semantic cache + FastAPI** — cluster-routed cosine similarity cache, exposed as a REST API

---

## Quickstart

```bash
# 1. Clone, cd in
git clone https://github.com/sreelakshmisajith05/trademarkia-semantic-search
cd trademarkia-semantic-search

# 2. Create venv & install deps
python -m venv venv
venv\Scripts\activate   # Windows

pip install -r requirements.txt

# 3. Build the corpus (embeddings + vector store)
python prepare_embeddings.py

# 4. Run fuzzy clustering
python clustering.py

# 5. Start the API
uvicorn main:app --reload --port 8000
```

Open `http://localhost:8000` to use the search UI.

> **Tip**: Generating embeddings locally takes ~2 minutes on CPU. Alternatively, open `colab_setup.ipynb` in Google Colab (free T4 GPU), run all cells, download the `embeddings.zip` it produces, and extract it into the project root.

---

## API

### `POST /query`

```json
{ "query": "What is the latest news about NASA?" }
```

Response:

```json
{
  "query": "What is the latest news about NASA?",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "result": [
    { "text": "...", "category": "sci.space", "similarity": 0.87 }
  ],
  "dominant_cluster": 4
}
```

On subsequent semantically similar queries:

```json
{
  "cache_hit": true,
  "matched_query": "What is the latest news about NASA?",
  "similarity_score": 0.93
}
```

### `GET /cache/stats`

```json
{ "total_entries": 12, "hit_count": 5, "miss_count": 7, "hit_rate": 0.417 }
```

### `DELETE /cache`

Flushes all cache entries and resets stats.

### `POST /cache/threshold`

```json
{ "threshold": 0.85 }
```

Update the similarity threshold at runtime without restarting.

---

## Design decisions

### Corpus cleaning

Raw 20 Newsgroups posts include headers (`From:`, `Subject:`, `Newsgroups:`) that trivially reveal the category — a model that learns from these isn't learning anything interesting. I strip headers, quoted reply lines (`> ...`), and signature blocks. Posts with fewer than 30 tokens after cleaning are dropped (~2k posts).

### Embedding model: `all-MiniLM-L6-v2`

* 384-dim output — manageable for an 18k corpus without a GPU
* Trained on diverse web/forum text, which maps reasonably to usenet posts
* Fast inference (~2 min for full corpus on CPU)
* Better alternatives exist (`all-mpnet-base-v2`) but the quality difference doesn't justify the 3× slowdown for this use case

### Vector store: pure numpy flat index

* No external dependencies — just numpy matrix multiply (`embeddings @ query`) for cosine similarity
* ~5ms for 18k documents on CPU
* Chose this over ChromaDB which requires C++ build tools to compile on Windows — unnecessary complexity for this scale

### Why K=15 clusters, not 20?

The 20 labelled categories aren't semantically distinct enough to warrant 20 clusters. Several `comp.*` groups (graphics, windows, ms-windows) cluster together naturally, and the three religion categories (atheism, christianity, misc.religion) are semantically adjacent. Silhouette scores plateau around K=13–16; I chose 15 as a round number that visually produces the most interpretable cluster contents.

### The fuzzifier m=2.0

The standard choice in the FCM literature. At m=1.5 assignments get suspiciously crisp (almost like k-means), at m=3.0 memberships flatten out too much for the cluster routing to be useful. 2.0 is a principled default.

### Cache threshold θ=0.88

* Below 0.80: too many false hits — "what is Python?" matches "what is a snake?"
* Above 0.95: almost no hits — only nearly-identical phrasings match
* 0.88 gives a good balance. The `/cache/threshold` endpoint lets you explore this live.

### Cluster-routed cache lookup

Without routing, a cache with N entries requires N cosine comparisons per query. With K=15 clusters and balanced buckets, that drops to ~N/15. On a cache of 10k entries that's a 15× speedup — not needed at small scale but the design scales.

---

## File structure

```
.
├── prepare_embeddings.py    # Part 1: clean, embed, persist to numpy store
├── vector_store.py          # Pure numpy flat index
├── clustering.py            # Part 2: Fuzzy C-Means from scratch
├── cache/
│   ├── __init__.py
│   └── semantic_cache.py    # Part 3: cluster-routed semantic cache
├── query_engine.py          # glue: embeddings + vector store + cache
├── api/
│   └── main.py              # Part 4: FastAPI endpoints + frontend serving
├── frontend/
│   └── index.html           # Dark-theme search UI with live cache stats
├── main.py                  # uvicorn entry point
├── colab_setup.ipynb        # Colab notebook for GPU-accelerated embedding
├── threshold_analysis.py    # Explore θ values
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Docker (bonus)

```bash
docker build -t newsgroups-search .

docker run -p 8000:8000 \
  -v $(pwd)/embeddings:/app/embeddings \
  newsgroups-search
```

The volume mount injects the pre-built embeddings into the container so you don't have to regenerate them inside the image.
