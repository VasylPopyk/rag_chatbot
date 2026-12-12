from pathlib import Path
import ingest
import retrieve
import chat
import evaluate


def run_all(force_reindex: bool = False):
    print("=== STEP 1: INDEXING ===")
    if force_reindex or not Path("index.npy").exists() or not Path("metadata.json").exists():
        ingest.main()
    else:
        print("index.npy and metadata.json already exist. Skipping re-indexing.")

    print("\n=== STEP 2: RETRIEVAL CALIBRATION ===")
    idx, meta = retrieve.load_store()
    for q in ["How do you prevent SQL injection?", "What is the recipe for chocolate cake?"]:
        hits = retrieve.retrieve(retrieve.embed_query(q), idx, meta, k=4, min_score=0.0)
        top = hits[0] if hits else {"score": 0.0, "source": "NONE"}
        print(f"Query: '{q}' -> Top score: {top['score']:.4f} ({top['source']})")

    print("\n=== STEP 3: AUTOMATED EVALUATION (5 ANSWERABLE + 3 UNANSWERABLE) ===")
    evaluate.main()

    print("\n=== STEP 4: INTERACTIVE CHATBOT (type 'exit' to quit) ===")
    while True:
        user_q = input("\nAsk: ").strip()
        if user_q.lower() in {"exit", "quit"}:
            break
        if not user_q:
            continue
        res = chat.answer(user_q, idx, meta, min_score=0.45)
        print(f"\nAnswer:\n{res['answer']}\n")
        print(f"Sources: {res['sources']}\n" + "-" * 50)


if __name__ == "__main__":
    run_all(force_reindex=False)