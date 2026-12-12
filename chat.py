import os
from dotenv import load_dotenv
from google import genai
from retrieve import load_store, embed_query, retrieve

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Calibrate this threshold after running `python retrieve.py` on your own docs
MIN_SCORE = 0.35


def call_llm(prompt: str) -> str:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f" | heading: {c['heading']} | chunk: {c['chunk_index']}]\n{c['text']}"
        for c in chunks
    )
    return (
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say so clearly and refuse to guess. "
        "Cite the source file for each claim.\n\n"
        "<context>\n" + context + "\n</context>\n\n"
        "Question: " + question
    )


def answer(question: str, index, metadata, llm_fn=call_llm, k: int = 4, min_score: float = MIN_SCORE) -> dict:
    q_vec = embed_query(question)
    chunks = retrieve(q_vec, index, metadata, k=k, min_score=min_score)

    if not chunks:
        return {
            "answer": "I don't have enough relevant information in the provided documents to answer that.",
            "sources": [],
            "chunks": [],
        }

    prompt = build_prompt(question, chunks)
    text = llm_fn(prompt)
    return {
        "answer": text,
        "sources": list(dict.fromkeys(c["source"] for c in chunks)),
        "chunks": chunks,
    }


if __name__ == "__main__":
    idx, meta = load_store()
    print("RAG Chatbot ready. Type 'exit' to quit.\n")
    while True:
        user_q = input("Ask: ").strip()
        if user_q.lower() in {"exit", "quit"}:
            break
        if not user_q:
            continue
        res = answer(user_q, idx, meta)
        print(f"\nAnswer:\n{res['answer']}\n")
        print(f"Sources: {res['sources']}\n" + "-" * 50)