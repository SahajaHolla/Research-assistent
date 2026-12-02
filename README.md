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
- **Multi-Document Search**: Supports querying individual PDFs or searching across your entire library of uploaded papers simultaneously (`document_id: null`) with document-diverse candidate selection.
- **Multi-Turn Chat & Agentic RAG**: Interactive `/chat` endpoint with conversation history, plus `/agent-query` powered by Gemini function calling (`search_document`, `search_all_documents`, `list_documents`).
- **Automated RAG Benchmarking**: Built-in evaluation framework (`/benchmark` and `evaluator.py`) measuring **Faithfulness**, **Answer Relevance**, and **Context Precision**.

---

## Tech Stack

- **Backend**: Python 3.12, FastAPI, Uvicorn, PyPDF, FAISS-CPU, rank-bm25, Sentence-Transformers, `google-genai`, Pydantic
- **Frontend**: React, Vite, Custom Dark Glassmorphism CSS, Nginx (production reverse proxy)
- **Deployment & Orchestration**: Docker, Docker Compose, AWS (ECR, EC2), Kubernetes (`Deployment`, `Service`, `ConfigMap`, `Secret`, `PersistentVolumeClaim`)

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

Start both backend and frontend (with Nginx `/api/` reverse proxy and persistent `./data` volume) using Docker Compose:

```bash
docker compose up --build
```

Open your browser at `http://localhost:5173`.

---

### Deploying on AWS (ECR + EC2) & Kubernetes

1. **Build & Push Docker Images to Amazon ECR**:
```bash
aws ecr get-login-password --region <AWS_REGION> | docker login --username AWS --password-stdin <AWS_ACCOUNT_ID>.dkr.ecr.<AWS_REGION>.amazonaws.com

docker build -t rpa-backend .
docker tag rpa-backend:latest <AWS_ACCOUNT_ID>.dkr.ecr.<AWS_REGION>.amazonaws.com/rpa-backend:latest
docker push <AWS_ACCOUNT_ID>.dkr.ecr.<AWS_REGION>.amazonaws.com/rpa-backend:latest

docker build -t rpa-frontend ./frontend
docker tag rpa-frontend:latest <AWS_ACCOUNT_ID>.dkr.ecr.<AWS_REGION>.amazonaws.com/rpa-frontend:latest
docker push <AWS_ACCOUNT_ID>.dkr.ecr.<AWS_REGION>.amazonaws.com/rpa-frontend:latest
```

2. **Deploy to Kubernetes (e.g., k3s on EC2 or EKS)**:
Update the ECR image URIs in `k8s/backend.yaml` and `k8s/frontend.yaml`, create the secret with your Gemini key, and apply all manifests:
```bash
kubectl create secret generic rpa-secrets \
  --from-literal=GEMINI_API_KEY="your_actual_gemini_api_key" \
  --dry-run=client -o yaml | kubectl apply -f -

kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/backend.yaml
kubectl apply -f k8s/frontend.yaml

kubectl get pods,svc
```

---

## API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/upload` | `POST` | Upload a PDF document and build FAISS + BM25 indices |
| `/query` | `POST` | Single-turn query (`document_id` optional; `null` queries all documents) |
| `/chat` | `POST` | Multi-turn conversational RAG (`document_id` optional; `null` queries all) |
| `/agent-query` | `POST` | Autonomous Agentic RAG loop using Gemini function calling tools |
| `/documents` | `GET` | List all uploaded documents and their metadata |
| `/documents/{document_id}` | `DELETE` | Delete a document and its FAISS/BM25 indices from memory and disk |
| `/benchmark` | `POST` | Run automated LLM-as-a-Judge RAG evaluation (`faithfulness`, `relevance`, `precision`) |
| `/health` | `GET` | Health check endpoint |

---

## Project Structure

```
research-paper-assistant/
├── backend/
│   ├── agent.py          # Autonomous Agentic RAG runner (Gemini function calling)
│   ├── benchmark.py      # Batch benchmarking CLI & runner
│   ├── bm25_store.py     # BM25 sparse keyword search index
│   ├── config.py         # Settings & environment configuration
│   ├── evaluator.py      # RAG triplet quality evaluator (faithfulness, relevance, precision)
│   ├── ingest.py         # PDF text extraction & sliding-window chunking
│   ├── main.py           # FastAPI app routes & startup index loader
│   ├── models.py         # Pydantic request & response schemas
│   └── rag.py            # FAISS store, hybrid RRF, cross-encoder re-ranking, Gemini generation
├── frontend/
│   ├── src/              # React components & glassmorphism CSS
│   ├── Dockerfile        # Multi-stage Vite + Nginx container build
│   ├── nginx.conf        # Nginx reverse proxy (/api -> backend:8000)
│   ├── package.json      # Node dependencies
│   └── vite.config.js    # Vite dev server & /api proxy configuration
├── k8s/
│   ├── configmap.yaml    # RAG hyperparameters & model configuration
│   ├── secret.yaml       # Secret template for GEMINI_API_KEY
│   ├── pvc.yaml          # PersistentVolumeClaim for PDFs & FAISS/BM25 indices
│   ├── backend.yaml      # FastAPI Deployment (with /health probes) & ClusterIP Service
│   └── frontend.yaml     # Nginx/React Deployment & NodePort Service (30080)
├── data/                 # Directory for PDF uploads and index storage
├── Dockerfile            # Backend FastAPI container specification
├── docker-compose.yml    # Local multi-container orchestration
├── requirements.txt      # Python dependencies
├── .env.example          # Sample environment file
└── README.md             # Project documentation
```

---

## License

MIT License
