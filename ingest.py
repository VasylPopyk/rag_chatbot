import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path("docs")
INDEX_FILE = Path("index.npy")
META_FILE = Path("metadata.json")
MODEL_NAME = "all-MiniLM-L6-v2"  # 384-dim local sentence-embedding model


def chunk_document(text: str, source: str, max_chars: int = 800) -> list[dict]:
    """Split on blank lines, merge into chunks up to max_chars, tracking headings."""
    chunks, current = [], ""
    current_heading = text.splitlines()[0].strip("# ").strip() if text.strip() else source
    chunk_idx = 0

    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if para.startswith("#"):
            current_heading = para.lstrip("#").strip()

        if len(current) + len(para) > max_chars and current:
            chunks.append({
                "source": source,
                "heading": current_heading,
                "chunk_index": chunk_idx,
                "text": current.strip(),
            })
            chunk_idx += 1
            current = f"[{current_heading}]\n"  # Repeat heading for context overlap

        current += para + "\n\n"

    if current.strip():
        chunks.append({
            "source": source,
            "heading": current_heading,
            "chunk_index": chunk_idx,
            "text": current.strip(),
        })
    return chunks


def build_index(embeddings: np.ndarray) -> np.ndarray:
    """Normalize rows so cosine similarity is a dot product."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, 1e-12, None)


def main():
    files = sorted(list(DOCS_DIR.glob("*.md")) + list(DOCS_DIR.glob("*.txt")))
    if not files:
        raise FileNotFoundError(f"No .md or .txt files found in {DOCS_DIR}/")

    all_chunks = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_document(text, source=path.name))

    print(f"Loaded {len(files)} documents -> {len(all_chunks)} chunks.")

    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in all_chunks]
    raw_vectors = model.encode(texts, show_progress_bar=True)
    normalized_index = build_index(np.array(raw_vectors, dtype=np.float32))

    np.save(INDEX_FILE, normalized_index)
    META_FILE.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {INDEX_FILE} ({normalized_index.shape}) and {META_FILE}.")


if __name__ == "__main__":
    main()