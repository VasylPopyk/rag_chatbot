import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_FILE = Path("index.npy")
META_FILE = Path("metadata.json")
MODEL_NAME = "all-MiniLM-L6-v2"

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def load_store():
    index = np.load(INDEX_FILE)
    metadata = json.loads(META_FILE.read_text(encoding="utf-8"))
    return index, metadata


def embed_query(question: str) -> np.ndarray:
    model = get_model()
    vec = model.encode([question])[0]
    return np.array(vec, dtype=np.float32)


def retrieve(
    query_vec: np.ndarray,
    index: np.ndarray,
    metadata: list[dict],
    k: int = 4,
    min_score: float = 0.35,
) -> list[dict]:
    q = query_vec / max(np.linalg.norm(query_vec), 1e-12)
    scores = index @ q
    top = np.argsort(-scores)[:k]
    results = []
    for i in top:
        score = float(scores[i])
        if score >= min_score:
            results.append({**metadata[i], "score": round(score, 4)})
    return results


if __name__ == "__main__":
    # Standalone retrieval calibration: check scores on known vs. unrelated queries
    idx, meta = load_store()
    sample_queries = [
        "How is the lab network configured?",
        "What is the recipe for chocolate cake?",
    ]
    for q in sample_queries:
        hits = retrieve(embed_query(q), idx, meta, k=4, min_score=0.0)
        print(f"\nQuery: {q}")
        for h in hits:
            print(f"  score={h['score']:.4f} | source={h['source']} | heading={h['heading']}")