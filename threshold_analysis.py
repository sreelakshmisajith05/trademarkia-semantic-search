"""
threshold_analysis.py — explores what different cache thresholds reveal.

Run this after setup to generate a small report on threshold behaviour.
This is the analysis the assignment asks for: not "which value is best"
but "what does each value tell us about the system".

Usage: python threshold_analysis.py
"""

import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from cache.semantic_cache import SemanticCache


# Pairs of queries with their "ground truth" — should they be a cache hit?
# 1 = yes (semantically equivalent), 0 = no (genuinely different)
TEST_PAIRS_TEXT = [
    # should hit
    ("What are the best graphics cards for gaming?",
     "Which GPU should I buy for gaming?", 1),
    ("Is there life on other planets?",
     "Do aliens exist in the universe?", 1),
    ("How do I configure X Windows on Linux?",
     "Setting up X11 on a Linux machine", 1),
    ("What is the best handgun for home defense?",
     "Which pistol should I buy to protect my house?", 1),
    ("Evidence for the existence of God",
     "Arguments for God's existence", 1),

    # should NOT hit
    ("How do I configure X Windows on Linux?",
     "Best practices for network security", 0),
    ("What are the symptoms of HIV?",
     "How to tune a car engine", 0),
    ("Is baseball better than hockey?",
     "Which programming language should I learn?", 0),
    ("What happened in the Gulf War?",
     "Tell me about the Israeli-Palestinian conflict", 0),
    ("How do I invest in stocks?",
     "What is the best diet for weight loss?", 0),
]


def main():
    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Embedding test pairs...")
    all_texts = [t for pair in TEST_PAIRS_TEXT for t in pair[:2]]
    all_embs = model.encode(all_texts, normalize_embeddings=True)

    # rebuild pairs with embeddings
    emb_pairs = []
    for i, (_, _, expected) in enumerate(TEST_PAIRS_TEXT):
        emb_pairs.append((all_embs[i * 2], all_embs[i * 2 + 1], expected))

    # create a dummy cache just to use the analysis method
    cache = SemanticCache(threshold=0.88, n_clusters=1)

    thresholds = [0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.93, 0.95]
    results = cache.explore_threshold(emb_pairs, thresholds)

    print("\n=== Threshold Analysis ===")
    print(f"{'θ':>6}  {'precision':>10}  {'recall':>8}  {'F1':>8}  {'TP':>4}  {'FP':>4}  {'FN':>4}")
    print("-" * 56)
    for θ, r in results.items():
        print(f"{θ:>6.2f}  {r['precision']:>10.3f}  {r['recall']:>8.3f}  "
              f"{r['f1']:>8.3f}  {r['tp']:>4}  {r['fp']:>4}  {r['fn']:>4}")

    print("""
Interpretation:
  Low θ (0.70): high recall, low precision — too many false hits.
    The system returns cached results for queries that aren't actually similar.

  High θ (0.95): high precision, low recall — almost nothing hits.
    Only near-identical phrasings match; the cache barely helps.

  θ ≈ 0.88: balanced. False positives are queries that are genuinely
    semantically related (e.g. "evidence for God" → "arguments for God's
    existence"). Whether those should be cache hits is a product decision,
    not a technical one.
""")


if __name__ == "__main__":
    main()
