# Research Paper Assistant — RAG System

An end-to-end Retrieval-Augmented Generation (RAG) app that answers natural-language questions
over uploaded PDF documents, with citations linking back to source pages, and a confidence-based
fallback that flags low-confidence retrievals instead of hallucinating an answer.

## Architecture

```
PDF upload
   │
   ▼
Text extraction (pypdf) ──▶ Chunking (with overlap, page numbers preserved)
   │
   ▼
Embedding (sentence-transformers) ──▶ FAISS vector index (persisted to disk)
   │
   ▼
User query ──▶ embed query ──▶ top-k similarity search in FAISS
   │
   ▼
Confidence check on top-k similarity scores
   │
   ├─ below threshold ──▶ return "not found in document" fallback (no LLM call)
   │
   └─ above threshold ──▶ retrieved chunks + query ──▶ LLM (Claude) ──▶ grounded answer
                                                                          + page citations
```

- **Backend:** FastAPI (`/upload`, `/query`, `/documents` endpoints)
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2` by default — runs locally, no API key needed)
- **Vector store:** FAISS (in-memory index, persisted to `data/index/` between runs)
- **Generation:** Anthropic Claude API (swap in any LLM by editing `backend/rag.py::generate_answer`)
- **Frontend:** React (Vite) — upload a PDF, ask questions, see the answer with page citations and
  a confidence indicator

## Why these choices (for your interview prep)

- **Chunking with overlap** — chunks of ~500 tokens with ~50 token overlap, so answers that span a
  chunk boundary aren't lost. Page number is stored as metadata on every chunk for citation.
- **FAISS over a full DB** — this project doesn't need multi-tenant metadata filtering, so a raw
  in-memory FAISS index (flat L2) is faster and simpler than standing up ChromaDB. Swap-in point is
  `backend/rag.py::VectorStore` if you want to compare against Chroma.
- **Confidence fallback** — computed from the top-1 cosine similarity score of the retrieved chunk.
  Below `CONFIDENCE_THRESHOLD` (default 0.35, tune in `.env`), the system returns a "not confident
  enough to answer from this document" message instead of calling the LLM — this is what stops the
  system from hallucinating on out-of-scope questions. This is the concrete mechanism behind your
  resume's "confidence-based fallback... improving answer reliability" bullet — go tune this
  threshold and measure the actual improvement on a small labeled test set so you have a real,
  defensible number.
- **Grounded prompting** — the system prompt (`backend/rag.py::SYSTEM_PROMPT`) explicitly instructs
  the model to answer only from the provided context and say so when it can't.

## Setup

### 1. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r ../requirements.txt
cp ../.env.example ../.env       # then add your ANTHROPIC_API_KEY
uvicorn main:app --reload --port 8000
```

The first run downloads the `all-MiniLM-L6-v2` embedding model (~90MB) from Hugging Face —
needs internet access once, then it's cached locally.

Get an Anthropic API key at https://console.anthropic.com if you don't have one.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Opens on `http://localhost:5173`, talking to the backend on `http://localhost:8000`.

### 3. Try it

1. Upload a PDF (a research paper, your own resume, anything with text).
2. Ask a question about its contents.
3. You'll get an answer with the source page number(s), and a confidence score. Ask something
   unrelated to the document to see the fallback trigger.

## Project structure

```
research-paper-assistant/
├── backend/
│   ├── main.py        # FastAPI app + routes
│   ├── ingest.py       # PDF text extraction + chunking
│   ├── rag.py           # embeddings, FAISS store, retrieval, generation, confidence logic
│   ├── config.py        # env-driven settings
│   └── models.py        # Pydantic request/response schemas
├── frontend/
│   └── src/App.jsx      # upload + query UI
├── requirements.txt
├── .env.example
└── README.md
```

## Extending it (good "what would you add next" answers for interviews)

- **Hybrid search:** add BM25 keyword scoring alongside FAISS similarity and combine scores
  (`rank_bm25` package is a quick way in).
- **Re-ranking:** after top-k retrieval, re-score candidates with a cross-encoder
  (`cross-encoder/ms-marco-MiniLM-L-6-v2` from sentence-transformers) before sending to the LLM.
- **Multi-document support:** the current index is per-session; persist per-document indices and
  let users query across a whole library.
- **Agentic extension:** wrap the retrieval step as a "tool" an LLM agent can choose to call
  (vs. always retrieving) — this is a natural bridge project if a JD asks about agentic AI.

## Deploying

The Flask/malware-detection project on your resume was deployed on Render — this FastAPI backend
deploys the same way (Render "Web Service", build command `pip install -r requirements.txt`, start
command `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`). Frontend deploys as a Render
"Static Site" after `npm run build`.
