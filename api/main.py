"""
Part 4: FastAPI service.

Endpoints:
  POST /query           — semantic search with cache
  GET  /cache/stats     — cache state
  DELETE /cache         — flush cache
  GET  /                — frontend UI
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from query_engine import QueryEngine


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = QueryEngine(
        store_path="./embeddings/vector_store.npz",
        texts_path="./embeddings/texts.pkl",
        clustering_path="./embeddings/clustering_result.pkl",
        cache_threshold=0.88,
    )
    yield


app = FastAPI(
    title="Newsgroups Semantic Search",
    description="Semantic search over 20 Newsgroups with fuzzy-cluster-routed caching.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Request / Response models --------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000,
                       example="What are the latest developments in space exploration?")


class QueryResponse(BaseModel):
    query: str
    cache_hit: bool
    matched_query: str | None
    similarity_score: float | None
    result: list | None
    dominant_cluster: int


class CacheStats(BaseModel):
    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float


class ThresholdUpdate(BaseModel):
    threshold: float = Field(..., ge=0.0, le=1.0)


# ---- Frontend -------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def frontend():
    """Serve the search UI."""
    html_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    return FileResponse(os.path.abspath(html_path))


# ---- API Endpoints --------------------------------------------------------

@app.post("/query", response_model=QueryResponse)
async def semantic_query(body: QueryRequest):
    """
    Embed the query, check the semantic cache, and return results.
    On a cache hit: returns the stored result from the matching previous query.
    On a miss: retrieves from vector store, stores in cache, returns fresh results.
    """
    engine: QueryEngine = app.state.engine
    try:
        result = engine.query(body.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return QueryResponse(**result)


@app.get("/cache/stats", response_model=CacheStats)
async def cache_stats():
    """Return current cache state: entry count, hit/miss counts, hit rate."""
    engine: QueryEngine = app.state.engine
    stats = engine.cache.stats
    return CacheStats(
        total_entries=stats["total_entries"],
        hit_count=stats["hit_count"],
        miss_count=stats["miss_count"],
        hit_rate=round(stats["hit_rate"], 4),
    )


@app.delete("/cache")
async def flush_cache():
    """Flush the entire cache and reset all stats."""
    engine: QueryEngine = app.state.engine
    engine.cache.flush()
    return {"message": "Cache flushed successfully.", "status": "ok"}


@app.post("/cache/threshold")
async def update_threshold(body: ThresholdUpdate):
    """Update similarity threshold at runtime without restarting."""
    engine: QueryEngine = app.state.engine
    old = engine.cache.threshold
    engine.set_threshold(body.threshold)
    return {
        "message": f"Threshold updated from {old} to {body.threshold}",
        "old_threshold": old,
        "new_threshold": body.threshold,
    }


@app.get("/health")
async def health():
    """Basic liveness check."""
    return {"status": "ok"}
