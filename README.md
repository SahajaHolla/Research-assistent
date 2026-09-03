# Research Paper Assistant — Advanced RAG & Agentic System

An end-to-end Retrieval-Augmented Generation (RAG) system built with **FastAPI**, **React (Vite)**, and **Google Gemini API**. It enables natural-language Q&A across uploaded research papers and PDFs, featuring **Hybrid Search (FAISS + BM25)**, **Cross-Encoder Re-ranking**, **Confidence-Based Fallback**, **Multi-Document Querying**, **Multi-Turn Chat Agent**, and an automated **RAG Benchmarking Suite**.

---

## Architecture

```
                       ┌───────────────────────┐
                       │   PDF Upload (/upload)│
                       └───────────┬───────────┘
                                   │
                                   ▼
                       ┌───────────────────────┐
                       │ Text Extraction (pypdf)│
                       │ & Chunking w/ Overlap │
                       └───────────┬───────────┘
                                   │
                 ┌─────────────────┴─────────────────┐
                 ▼                                   ▼
   ┌───────────────────────────┐       ┌───────────────────────────┐
   │ FAISS Dense Vector Store  │       │     BM25 Keyword Index    │
   │ (sentence-transformers)   │       │       (rank-bm25)         │
   └─────────────┬─────────────┘       └─────────────┬─────────────┘
                 │                                   │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                       ┌───────────────────────┐
                       │ Reciprocal Rank Fusion│
                       │     (RRF Hybrid K)    │
                       └───────────┬───────────┘
                                   │
                                   ▼
                       ┌───────────────────────┐
                       │ Cross-Encoder Re-Rank │
                       │    (ms-marco-MiniLM)  │
                       └───────────┬───────────┘
                                   │
                                   ▼
                       ┌───────────────────────┐
                       │    Confidence Check   │
                       └───────────┬───────────┘
                                   │
         ┌─────────────────────────┴─────────────────────────┐
         │ Score < Threshold                                 │ Score >= Threshold
         ▼                                                   ▼
┌───────────────────────────────┐           ┌─────────────────────────────────┐
│ Return Fallback Notice        │           │ Grounded Prompting + Context    │
│ "Not found / Low confidence"  │           │  ──▶ LLM (Google Gemini API)    │
│ (Zero LLM Hallucination)      │           │  ──▶ Answer with Page Citations │
└───────────────────────────────┘           └─────────────────────────────────┘
```

---

## Key Features

- **Hybrid Retrieval (FAISS + BM25)**: Combines dense vector semantic search (`sentence-transformers/all-MiniLM-L6-v2`) with sparse keyword matching (`rank-bm25`) using **Reciprocal Rank Fusion (RRF)** for optimal retrieval recall.
- **Cross-Encoder Re-Ranking**: Re-scores and filters top candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` to prioritize exact contextual relevance before calling the LLM.
- **Confidence-Based Fallback**: Computes normalized retrieval confidence scores. Queries below the configurable threshold (`CONFIDENCE_THRESHOLD=0.35`) bypass LLM generation and return a clear fallback message, preventing hallucinations on out-of-scope questions.
- **Google Gemini Integration**: Powered by the official `google-genai` SDK using high-efficiency models such as `gemini-3.5-flash-lite` or `gemini-3.7-flash`.
- **Multi-Document Search**: Supports querying individual PDFs (`/query`) or searching across your entire library of uploaded papers simultaneously (`/query-all`).
- **Multi-Turn Chat Agent**: Interactive agent endpoint (`/chat`) that maintains conversation history while leveraging document retrieval tools.
- **Automated RAG Benchmarking**: Built-in evaluation framework (`/benchmark` and `evaluator.py`) measuring **Groundedness**, **Answer Relevance**, and **Context Precision**.

---

## Tech Stack

- **Backend**: Python 3.10+, FastAPI, Uvicorn, PyPDF, FAISS-CPU, rank-bm25, Sentence-Transformers, `google-genai`, Pydantic
- **Frontend**: React, Vite, TailwindCSS
- **Deployment**: Docker & Docker Compose support

---

## Getting Started

### Prerequisites
- Python 3.10+
- Node.js 18+
- Google Gemini API key (Get a free key at [Google AI Studio](https://aistudio.google.com/apikey))

---

### Setup & Installation

#### 1. Configure Environment Variables

Copy `.env.example` to `.env` in the project root:

```bash
cp .env.example .env
```

Edit `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

#### 2. Backend Setup

```bash
cd backend
python -m venv venv

# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

pip install -r ../requirements.txt
uvicorn main:app --reload --port 8000
```

The FastAPI server will start at `http://localhost:8000`. API documentation is available at `http://localhost:8000/docs`.

#### 3. Frontend Setup

In a new terminal window:

```bash
cd frontend
npm install
npm run dev
```

Open your browser at `http://localhost:5173`.

---

### Running with Docker Compose

Alternatively, start both backend and frontend using Docker:

```bash
docker-compose up --build
```

---

## API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/upload` | `POST` | Upload a PDF document and build FAISS + BM25 indices |
| `/query` | `POST` | Query a specific document with grounded answer & page citations |
| `/query-all` | `POST` | Query across all uploaded documents in the library |
| `/chat` | `POST` | Multi-turn conversational endpoint with RAG context |
| `/documents` | `GET` | List all uploaded documents and their metadata |
| `/benchmark` | `POST` | Run automated RAG quality evaluation on test triplets |
| `/health` | `GET` | Health check endpoint |

---

## Project Structure

```
research-paper-assistant/
├── backend/
│   ├── agent.py          # Multi-turn chat agent runner
│   ├── benchmark.py      # Batch benchmarking CLI & runner
│   ├── bm25_store.py     # BM25 sparse keyword search index
│   ├── config.py         # Settings & environment configuration
│   ├── evaluator.py      # RAG triplet quality evaluator (groundedness, precision)
│   ├── ingest.py         # PDF text extraction & chunking logic
│   ├── main.py           # FastAPI app routes & endpoint handlers
│   ├── models.py         # Pydantic request & response schemas
│   └── rag.py            # FAISS store, hybrid retrieval, re-ranking, & Gemini LLM pipeline
├── frontend/
│   ├── src/              # React components & UI logic
│   ├── Dockerfile        # Frontend container specification
│   ├── package.json      # Node dependencies
│   └── vite.config.js    # Vite configuration
├── data/                 # Directory for PDF uploads and index storage
├── Dockerfile            # Backend container specification
├── docker-compose.yml    # Docker orchestration setup
├── requirements.txt      # Python dependencies
├── .env.example          # Sample environment file
└── README.md             # Project documentation
```

---

## License

MIT License
