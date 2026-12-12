import json
import random
from pathlib import Path
from retrieve import load_store
from chat import answer, client

DOCS_DIR = Path("docs")

UNANSWERABLE_CASES = [
    {"question": "What is the Wi-Fi password for the corporate headquarters in Tokyo?", "expected_source": "NONE", "answerable": False},
    {"question": "How many employees work in the HR department?", "expected_source": "NONE", "answerable": False},
    {"question": "What was the Q3 revenue of Apple in 2024?", "expected_source": "NONE", "answerable": False},
]


def generate_cases_from_docs(n: int = 5) -> list[dict]:
    files = sorted(list(DOCS_DIR.glob("*.md")) + list(DOCS_DIR.glob("*.txt")))
    if not files:
        raise FileNotFoundError(f"No .md or .txt files found in {DOCS_DIR}/")

    sampled = random.sample(files, min(n, len(files)))
    doc_snippets = "\n\n---\n\n".join(
        f"FILENAME: {f.name}\nCONTENT:\n{f.read_text(encoding='utf-8')[:1500]}"
        for f in sampled
    )

    prompt = (
        "Read the documents below and generate 1 specific, factual question per document "
        "that can only be answered using that document. "
        "Return ONLY valid JSON as a list of objects with keys: "
        '"question", "expected_source", and "answerable" (set to true).\n\n'
        f"{doc_snippets}"
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    raw = response.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(raw)


def main():
    answerable_cases = generate_cases_from_docs(5)
    test_cases = answerable_cases + UNANSWERABLE_CASES

    print("# Generated TEST_CASES (copy into your notes/repo for reproducibility):")
    print("TEST_CASES =", json.dumps(test_cases, indent=4))
    print("\n" + "=" * 80 + "\n")

    idx, meta = load_store()
    print("| Question | Expected Source | Retrieved Sources | Top Score | Retrieval Hit? | Answer Preview |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")

    for case in test_cases:
        res = answer(case["question"], idx, meta)
        top_score = res["chunks"][0]["score"] if res["chunks"] else 0.0
        sources_str = ", ".join(res["sources"]) if res["sources"] else "NONE"

        if case["answerable"]:
            hit = "PASS" if case["expected_source"] in res["sources"] else "FAIL"
        else:
            hit = "PASS (Refused)" if not res["sources"] else "CHECK"

        preview = res["answer"].replace("\n", " ")[:110] + "..."
        print(f"| {case['question']} | {case['expected_source']} | {sources_str} | {top_score:.4f} | {hit} | {preview} |")


if __name__ == "__main__":
    main()