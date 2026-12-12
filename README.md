<div align="center">

# 🔍 Local-Index RAG Chatbot

**A lightweight, transparent Retrieval-Augmented Generation chatbot, built from scratch.**
Grounded, source-cited answers, and an honest "I don't know" when the docs don't have it.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/Search-NumPy%20cosine-013243?logo=numpy&logoColor=white)
![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-orange)
![LLM](https://img.shields.io/badge/LLM-Gemini-4285F4?logo=google&logoColor=white)

🇬🇧 **English** · [🇺🇦 Українська](README.uk.md)

</div>

---

## 📖 Overview

This project is a RAG chatbot with no heavy frameworks and no vector database. Everything is plain Python:

- **Local sentence embeddings** (`all-MiniLM-L6-v2`)
- **NumPy cosine similarity** for retrieval
- **Gemini** (`gemini-3.5-flash-lite`) for the final, grounded answer

Every piece is small enough to read, inspect and debug.

---

## ✨ Features

| | Feature | Description |
| :-: | :-- | :-- |
| 🧠 | **Zero-quota local embeddings** | Documents and queries are embedded locally with `sentence-transformers/all-MiniLM-L6-v2` (384-dim vectors), so there are no embedding API rate limits. |
| 🗂️ | **Inspectable vector index** | Normalized embeddings live in a NumPy matrix (`index.npy`) next to structured JSON metadata (`metadata.json`), searched via fast dot-product cosine similarity. |
| ✂️ | **Structure-aware chunking** | Markdown and plain-text files are split on paragraph and heading boundaries, preserving `source`, `heading` and `chunk_index`. |
| 🛡️ | **Strict grounding & two-stage refusal** | Low-similarity queries are filtered by a calibrated threshold (`MIN_SCORE = 0.45`). The LLM is then told to answer strictly from the retrieved context, or refuse. |
| ⚡ | **One-command pipeline** | `run.py` handles indexing, retrieval calibration, automated evaluation and interactive chat in a single command. |

---

## 🏗️ Architecture

```text
docs/*.md ──► ingest.py ──► index.npy + metadata.json
                                      │
User Query ──► retrieve.py (Cosine Similarity + Threshold)
                                      │
                               Top-k Chunks
                                      │
                                  chat.py ──► Gemini LLM ──► Grounded Answer + Citations
```

### 📁 Project Structure

```text
RAG_chatbot/
├── docs/               # Source Markdown / plain-text knowledge base
├── ingest.py           # Paragraph/heading chunker & local embedding indexer
├── retrieve.py         # Cosine similarity search & standalone score calibration
├── chat.py             # Grounded prompt builder, refusal guard & LLM wrapper
├── evaluate.py         # Automated evaluation harness (answerable + unanswerable)
├── run.py              # Single-command runner for the full pipeline
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── .gitignore          # Excludes .env, venv/, cached models, and generated indexes
```

---

## 🚀 Quickstart

### 1️⃣ Clone & set up the environment

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2️⃣ Configure your API key

Copy `.env.example` to `.env` and add your Gemini API key:

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=your_api_key_here
```

### 3️⃣ Add documents & run

Place your sanitized `.md` or `.txt` files inside `docs/` (with a clear title on the first line), then run:

```bash
python run.py
```

This will automatically:

1. 🏗️ Build `index.npy` and `metadata.json` (if not already present).
2. 📐 Run standalone retrieval calibration checks.
3. ✅ Execute the evaluation suite (answerable and unanswerable questions).
4. 💬 Launch the interactive Q&A prompt.

---

## 📊 Evaluation & Threshold Calibration

To prevent hallucinations on out-of-scope questions, retrieval similarity scores were calibrated on known answerable and unanswerable questions:

| Query type | Top cosine score |
| :-- | :-: |
| ✅ Answerable | `0.70` – `0.85` |
| ❌ Unanswerable | `0.00` – `0.37` |
| 🎯 **Chosen cutoff (`MIN_SCORE`)** | **`0.45`** |

The cutoff sits in the gap, cleanly separating relevant context from noise *before* the LLM is ever called.

### Sample Evaluation Results

| Question | Expected Source | Retrieved Sources | Top Score | Result |
| :-- | :-- | :-- | :-: | :-: |
| What are the three main mechanisms to defend against clickjacking attacks? | `Clickjacking_Defense_Cheat_Sheet.md` | `Clickjacking_Defense_Cheat_Sheet.md` | `0.8150` | ✅ PASS |
| In what standard is the OpenID Connect ID token defined as a JWT? | `JSON_Web_Token_Cheat_Sheet.md` | `JSON_Web_Token_Cheat_Sheet.md` | `0.7970` | ✅ PASS |
| To which cheat sheet was Injection Prevention in Java moved? | `Injection_Prevention_in_Java_Cheat_Sheet.md` | `Injection_Prevention_in_Java_Cheat_Sheet.md` | `0.8508` | ✅ PASS |
| According to DoS fundamentals, "availability" is part of which triad? | `Denial_of_Service_Cheat_Sheet.md` | `Denial_of_Service_Cheat_Sheet.md` | `0.7065` | ✅ PASS |
| What is the Wi-Fi password for the corporate headquarters in Tokyo? | `NONE` | `NONE` (below `0.45` threshold) | `0.3738` | ✅ PASS (Refused) |
| How many employees work in the HR department? | `NONE` | `NONE` | `0.0000` | ✅ PASS (Refused) |
| What was the Q3 revenue of Apple in 2024? | `NONE` | `NONE` | `0.0000` | ✅ PASS (Refused) |

---

## 🛡️ Security & Design Notes

> [!WARNING]
> Only index documents you control and trust.

- 🔐 **Index trust boundary:** Only sanitized documents you control should be placed in `docs/`. Never index credentials, API keys or private network topology.
- 💉 **Prompt injection awareness:** Wrapping retrieved chunks in `<context>` tags helps structure the prompt, but the LLM still processes context as text. Untrusted documents can still attempt indirect prompt injection.
- 🔒 **Data privacy:** Embeddings are computed locally, but retrieved text chunks are sent to the Gemini API during generation. Apply the same redaction standards to indexed documents as you would to API logs.

---

## 📝 Architecture Q&A (Self-Check)

<details>
<summary><b>1. What are the four stages of the RAG pipeline?</b></summary>

- **Chunking & Indexing (`ingest.py`):** Splits documents by paragraph/heading, attaches metadata, encodes vectors locally and saves normalized embeddings.
- **Retrieval (`retrieve.py`):** Embeds the incoming query with the same model and selects the top-*k* chunks above `MIN_SCORE` using dot-product cosine similarity.
- **Prompt Construction (`chat.py`):** Wraps retrieved chunks with source labels and explicit grounding/refusal rules.
- **Generation (`chat.py`):** Queries Gemini to produce a cited answer grounded in the context, or a refusal.

</details>

<details>
<summary><b>2. Why must documents and queries use the exact same embedding model?</b></summary>

Different models map text into incompatible vector spaces. Comparing vectors from different models yields meaningless cosine similarity scores.

</details>

<details>
<summary><b>3. Why is chunk metadata essential?</b></summary>

Storing `source`, `heading` and `chunk_index` enables verifiable inline citations and lets you audit whether retrieval surfaced the right document during evaluation.

</details>

<details>
<summary><b>4. What is the role of the refusal instruction?</b></summary>

It forces the model to rely exclusively on `<context>` and abstain when evidence is absent, preventing fallback to pre-training knowledge.

</details>

<details>
<summary><b>5. How is the minimum similarity threshold chosen?</b></summary>

Empirically: compare top cosine scores on known answerable queries (`~0.70+`) against unrelated queries (`~0.37` or lower), then set `MIN_SCORE = 0.45` in the gap.

</details>

<details>
<summary><b>6. Why don't XML tags neutralize prompt injection?</b></summary>

`<context>` tags are plain tokens with no privilege separation. Malicious text inside an indexed document can still influence model behavior.

</details>

<details>
<summary><b>7. How can retrieval be tested independently of generation?</b></summary>

Run `retrieve.py` standalone (or with a stub `llm_fn`) to verify that the expected source files rank in the top-*k* before spending any LLM API calls.

</details>

---

<div align="center">

Made with ☕ and NumPy

</div>