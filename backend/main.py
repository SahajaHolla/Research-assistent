import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from agent import AgentRunner
from config import settings
from ingest import chunk_pages, extract_pages
import time
from evaluator import evaluate_rag_triplet
from models import (
    BenchmarkRequest, BenchmarkResponse, BenchmarkResultItem,
    ChatMessage, ChatRequest, ChatResponse,
    Citation, DocumentInfo, QueryRequest, QueryResponse, UploadResponse,
)
from rag import VectorStore, answer_question, answer_all_documents

app = FastAPI(title="Research Paper Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory registry
_stores: dict[str, VectorStore] = {}
_doc_meta: dict[str, DocumentInfo] = {}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.on_event("startup")
def load_existing_indices():
    """Load previously persisted FAISS and BM25 indices on server startup."""
    for meta_file in settings.index_dir.glob("*.meta.pkl"):
        if meta_file.name.endswith("_chunks_bm25.pkl"):
            continue
        doc_id = meta_file.name.replace(".meta.pkl", "")
        if doc_id not in _stores:
            store = VectorStore(doc_id)
            if store.load():
                _stores[doc_id] = store
                filename = store.chunks[0].filename if store.chunks and hasattr(store.chunks[0], "filename") and store.chunks[0].filename else f"{doc_id}.pdf"
                pages = max([c.page for c in store.chunks]) if store.chunks else 1
                _doc_meta[doc_id] = DocumentInfo(
                    document_id=doc_id,
                    filename=filename,
                    num_chunks=len(store.chunks),
                    num_pages=pages,
                )



# ---- Upload ----------------------------------------------------------------
@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    document_id = str(uuid.uuid4())[:8]
    dest = settings.uploads_dir / f"{document_id}_{file.filename}"
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    pages = extract_pages(str(dest))
    if not any(p.strip() for p in pages):
        raise HTTPException(422, "Could not extract any text from this PDF.")

    chunks = chunk_pages(pages)
    # Annotate chunks with document metadata
    for c in chunks:
        c.document_id = document_id
        c.filename = file.filename

    store = VectorStore(document_id)
    store.build(chunks)
    _stores[document_id] = store

    info = DocumentInfo(
        document_id=document_id,
        filename=file.filename,
        num_chunks=len(chunks),
        num_pages=len(pages),
    )
    _doc_meta[document_id] = info
    return UploadResponse(**info.model_dump())


# ---- Documents list --------------------------------------------------------
@app.get("/documents", response_model=list[DocumentInfo])
def list_documents():
    return list(_doc_meta.values())


# ---- Delete document --------------------------------------------------------
@app.delete("/documents/{document_id}")
def delete_document(document_id: str):
    if document_id not in _doc_meta and document_id not in _stores:
        raise HTTPException(404, "Document not found.")

    meta = _doc_meta.pop(document_id, None)
    _stores.pop(document_id, None)

    # Clean up index files
    for ext in [".faiss", ".meta.pkl", "_bm25.pkl", "_chunks_bm25.pkl"]:
        p = settings.index_dir / f"{document_id}{ext}"
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass

    # Clean up uploaded PDF file if found
    if meta:
        dest = settings.uploads_dir / f"{document_id}_{meta.filename}"
        if dest.exists():
            try:
                dest.unlink()
            except Exception:
                pass

    return {"status": "deleted", "document_id": document_id}


# ---- Simple RAG query ------------------------------------------------------
@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if req.document_id:
        store = _stores.get(req.document_id)
        if store is None:
            store = VectorStore(req.document_id)
            if not store.load():
                raise HTTPException(404, "Unknown document_id — upload the document first.")
            _stores[req.document_id] = store
        answer, confidence, is_fallback, citations = answer_question(store, req.question)
    else:
        if not _stores:
            raise HTTPException(404, "No documents uploaded yet.")
        answer, confidence, is_fallback, citations = answer_all_documents(_stores, req.question)

    return QueryResponse(
        answer=answer,
        confidence=confidence,
        is_fallback=is_fallback,
        citations=[Citation(**c) for c in citations],
    )


# ---- Chat (multi-turn) ----------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    history = [{"role": m.role, "content": m.content} for m in req.history]
    if req.document_id:
        store = _stores.get(req.document_id)
        if store is None:
            store = VectorStore(req.document_id)
            if not store.load():
                raise HTTPException(404, "Unknown document_id — upload the document first.")
            _stores[req.document_id] = store
        answer, confidence, is_fallback, citations = answer_question(
            store, req.question, history=history
        )
    else:
        if not _stores:
            raise HTTPException(404, "No documents uploaded yet.")
        answer, confidence, is_fallback, citations = answer_all_documents(
            _stores, req.question, history=history
        )

    return ChatResponse(
        answer=answer,
        confidence=confidence,
        is_fallback=is_fallback,
        citations=[Citation(**c) for c in citations],
    )



# ---- Agentic query ---------------------------------------------------------
@app.post("/agent-query")
def agent_query(req: ChatRequest):
    if not settings.gemini_api_key:
        raise HTTPException(500, "GEMINI_API_KEY not configured.")

    runner = AgentRunner(_stores, _doc_meta)
    history = [{"role": m.role, "content": m.content} for m in req.history]

    try:
        result = runner.run(
            question=req.question,
            document_id=req.document_id,
            history=history,
        )
    except Exception as e:
        raise HTTPException(500, f"Agent error: {str(e)}")

    return result


# ---- RAG Benchmark & Evaluation ----------------------------------------------
@app.post("/benchmark", response_model=BenchmarkResponse)
def benchmark_rag(req: BenchmarkRequest):
    if not _stores:
        raise HTTPException(404, "No documents uploaded to benchmark against.")

    test_questions = req.test_questions or [
        "What are the main topics and objectives discussed in the document?",
        "What key methodologies, tools, or frameworks are mentioned?",
        "What qualifications, results, or key requirements are outlined?",
    ]

    results: List[BenchmarkResultItem] = []
    
    for q in test_questions:
        start_t = time.time()
        if req.document_id and req.document_id in _stores:
            store = _stores[req.document_id]
            answer, confidence, is_fallback, citations = answer_question(store, q)
        else:
            answer, confidence, is_fallback, citations = answer_all_documents(_stores, q)
        latency_ms = (time.time() - start_t) * 1000.0

        snippets = [c["snippet"] for c in citations]
        eval_scores = evaluate_rag_triplet(q, snippets, answer)

        results.append(BenchmarkResultItem(
            question=q,
            answer=answer,
            latency_ms=round(latency_ms, 2),
            confidence=round(confidence, 2),
            faithfulness=round(eval_scores["faithfulness"], 2),
            answer_relevance=round(eval_scores["answer_relevance"], 2),
            context_precision=round(eval_scores["context_precision"], 2),
            reasoning=eval_scores["reasoning"],
        ))

    if not results:
        raise HTTPException(400, "Benchmark evaluation yielded no results.")

    n = len(results)
    mean_faith = sum(r.faithfulness for r in results) / n
    mean_rel = sum(r.answer_relevance for r in results) / n
    mean_prec = sum(r.context_precision for r in results) / n
    mean_lat = sum(r.latency_ms for r in results) / n

    return BenchmarkResponse(
        document_id=req.document_id,
        total_evaluations=n,
        mean_faithfulness=round(mean_faith, 2),
        mean_answer_relevance=round(mean_rel, 2),
        mean_context_precision=round(mean_prec, 2),
        mean_latency_ms=round(mean_lat, 2),
        results=results,
    )

