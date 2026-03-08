"""
Part 1: Data prep + embedding pipeline.

The 20newsgroups corpus is famously messy — headers contain newsgroup names
which would make any classifier (or embedder) cheat trivially. I strip those
and also remove quoted reply blocks because they're mostly noise that would
inflate similarity between unrelated posts that happen to quote the same source.

Embedding model choice: all-MiniLM-L6-v2
- 384-dim output keeps memory sane for a 20k corpus
- Trained on a variety of web/forum text, which is a decent match for usenet
- Fast enough that re-embedding the full corpus on a laptop takes ~2 min
- Not perfect (mpnet-base-v2 would be better quality), but a pragmatic choice

Vector store: custom numpy flat index (see vector_store.py)
- No external dependencies, no C++ compilation required
- For N=18k and D=384 a flat matrix multiply is ~5ms per query — fast enough
- Would need an ANN index (HNSW/FAISS) at 1M+ docs, but that's not this problem
"""

import re
import os
import pickle
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
from vector_store import NumpyVectorStore


# ---- text cleaning --------------------------------------------------------

def clean_post(text: str) -> str:
    """
    Strip the parts of a usenet post that don't carry topical signal.

    Headers (From:, Subject:, etc.) are removed because they'd let the model
    short-circuit on metadata instead of content. Quoted reply lines ("> ")
    are removed because they're someone else's text copied in, and signature
    blocks ("-- ") are mostly noise.
    """
    # drop the header block (everything before the first blank line)
    if "\n\n" in text:
        text = text.split("\n\n", 1)[1]

    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        # skip quoted reply lines
        if stripped.startswith(">"):
            continue
        # stop at signature separator
        if stripped == "--":
            break
        lines.append(line)

    cleaned = "\n".join(lines).strip()
    # collapse runs of blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def is_useful(text: str, min_tokens: int = 30) -> bool:
    """
    Discard posts that are too short to produce a meaningful embedding.
    30 tokens (~20 words) is the cutoff — anything shorter is usually a
    one-liner reply with no standalone semantic content.
    """
    return len(text.split()) >= min_tokens


# ---- main pipeline --------------------------------------------------------

def prepare_and_embed(
    embedding_model: str = "all-MiniLM-L6-v2",
    batch_size: int = 256,
) -> dict:
    """
    Download the corpus, clean it, embed it, and save to disk.
    Returns artefact dict used by clustering and query engine.
    """
    print("Loading 20 Newsgroups dataset...")
    raw = fetch_20newsgroups(subset="all", remove=(), shuffle=True, random_state=42)
    print(f"Raw corpus: {len(raw.data)} documents, {len(raw.target_names)} categories")

    # clean and filter
    docs, labels, label_names = [], [], []
    for text, target in zip(raw.data, raw.target):
        cleaned = clean_post(text)
        if is_useful(cleaned):
            docs.append(cleaned)
            labels.append(int(target))
            label_names.append(raw.target_names[target])

    print(f"After cleaning: {len(docs)} documents retained "
          f"({len(raw.data) - len(docs)} dropped as too short/empty)")

    # embed
    print(f"\nLoading embedding model: {embedding_model}")
    model = SentenceTransformer(embedding_model)

    print("Embedding documents (this takes a few minutes on CPU)...")
    embeddings = model.encode(
        docs,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,   # L2-normalise → cosine sim = dot product
    )
    print(f"Embedding matrix: {embeddings.shape}")

    # build and save the numpy vector store
    os.makedirs("./embeddings", exist_ok=True)
    store = NumpyVectorStore()
    store.build(
        embeddings=embeddings,
        docs=docs,
        labels=np.array(labels),
        label_names=label_names,
    )
    store.save(
        path="./embeddings/vector_store.npz",
        texts_path="./embeddings/texts.pkl",
    )

    # also save the full artefact dict for the clustering step
    artefacts = {
        "embeddings": embeddings.astype(np.float32),
        "docs": docs,
        "labels": np.array(labels),
        "label_names": label_names,
        "category_names": raw.target_names,
        "embedding_model": embedding_model,
    }
    with open("./embeddings/corpus_artefacts.pkl", "wb") as f:
        pickle.dump(artefacts, f)
    print("Saved artefacts to ./embeddings/corpus_artefacts.pkl")

    return artefacts


if __name__ == "__main__":
    prepare_and_embed()
    print("\nDone. Run clustering.py next.")
