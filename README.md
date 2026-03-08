# Trademarkia AI/ML Engineer Task — Semantic Search over 20 Newsgroups

## What this does

A semantic search system built on top of the [20 Newsgroups dataset](https://archive.ics.uci.edu/dataset/113/twenty+newsgroups). Three core parts:

1. **Embedding + vector store** — cleans the corpus, embeds with `all-MiniLM-L6-v2`, persists in ChromaDB
2. **Fuzzy clustering** — Fuzzy C-Means (FCM) implemented from scratch, assigns each document a *distribution* over 15 clusters
3. **Semantic cache + FastAPI** — cluster-routed cosine similarity cache, exposed as a REST API

---

## Quickstart

```bash
# 1. Clone, cd in
git clone <your-repo>
cd trademarkia-task

# 2. Create venv + install deps
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Build the corpus (embeddings + vector store)
python prepare_embeddings.py

# 4. Run fuzzy clustering
python clustering.py

# 5. Start the API
uvicorn main:app --reload --port 8000
```

Or just run `bash setup.sh` for steps 2–4 in one go.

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
  "similarity_score": 0.93,
  ...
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
- 384-dim output — manageable for an 18k corpus without a GPU
- Trained on diverse web/forum text, which maps reasonably to usenet posts
- Fast inference (~2 min for full corpus on CPU)
- Better alternatives exist (`all-mpnet-base-v2`) but the quality difference doesn't justify the 3× slowdown for this use case

### Vector store: ChromaDB
- Persistent without a separate server process
- Native cosine similarity
- Simple enough that I can reason about what it's doing
- Not suitable for production at 100M+ documents, but fine here

### Why K=15 clusters, not 20?
The 20 labelled categories aren't semantically distinct enough to warrant 20 clusters. Several `comp.*` groups (graphics, windows, ms-windows) cluster together naturally, and the three religion categories (atheism, christianity, misc.religion) are semantically adjacent. Silhouette scores plateau around K=13–16; I chose 15 as a round number that visually produces the most interpretable cluster contents.

### The fuzzifier m=2.0
The standard choice in the FCM literature. At m=1.5 assignments get suspiciously crisp (almost like k-means), at m=3.0 memberships flatten out too much for the cluster routing to be useful. 2.0 is a principled default.

### Cache threshold θ=0.88
- Below 0.80: too many false hits — "what is Python?" matches "what is a snake?" 
- Above 0.95: almost no hits — only nearly-identical phrasings match
- 0.88 gives a good balance. The `/cache/threshold` endpoint lets you explore this live.

### Cluster-routed cache lookup
Without routing, a cache with N entries requires N cosine comparisons per query. With K=15 clusters and balanced buckets, that drops to ~N/15. On a cache of 10k entries that's a 15× speedup — not needed at small scale but the design scales.

---

## File structure

```
.
├── prepare_embeddings.py   # Part 1: clean, embed, persist to ChromaDB
├── clustering.py           # Part 2: Fuzzy C-Means from scratch
├── cache/
│   ├── __init__.py
│   └── semantic_cache.py   # Part 3: cluster-routed semantic cache
├── query_engine.py         # glue: embeddings + ChromaDB + cache
├── api/
│   └── main.py             # Part 4: FastAPI endpoints
├── main.py                 # uvicorn entry point
├── requirements.txt
├── setup.sh
├── Dockerfile
└── README.md
```

---

## Docker (bonus)

```bash
# build (assumes embeddings + chroma_store already exist locally)
docker build -t newsgroups-search .

# run
docker run -p 8000:8000 \
  -v $(pwd)/chroma_store:/app/chroma_store \
  -v $(pwd)/embeddings:/app/embeddings \
  newsgroups-search
```

The volume mounts are important — they inject the pre-built embeddings and vector store into the container so you don't have to rebuild them inside the image.
