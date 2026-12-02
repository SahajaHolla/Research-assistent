"""
Core RAG pipeline: embed chunks -> index in FAISS -> hybrid search (FAISS + BM25)
-> cross-encoder re-rank -> confidence check -> LLM generation with citations.
"""
import math
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from google import genai
from sentence_transformers import SentenceTransformer, CrossEncoder

from bm25_store import BM25Store
from config import settings
from ingest import Chunk

SYSTEM_PROMPT = """You are a research paper assistant. Answer the user's question using ONLY the
provided context excerpts from the document. Follow these rules strictly:

1. If the context does not contain enough information to answer confidently, say so explicitly
   instead of guessing or using outside knowledge.
2. Do not invent facts, numbers, or citations that are not present in the context.
3. Keep answers concise and directly grounded in the excerpts provided.
4. When you use a specific excerpt, refer to it naturally (e.g. "According to the section on...").
5. If excerpts come from different documents, mention which document each fact is from.
"""

# ---------------------------------------------------------------------------
# Lazy-loaded models
# ---------------------------------------------------------------------------
_embedder: Optional[SentenceTransformer] = None
_reranker: Optional[CrossEncoder] = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(settings.rerank_model)
    return _reranker


def embed_texts(texts: List[str]) -> np.ndarray:
    model = get_embedder()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype="float32")


# ---------------------------------------------------------------------------
# Confidence normalisation
# ---------------------------------------------------------------------------
def _normalize_confidence(raw_score: float, ce_score: Optional[float] = None) -> float:
    """Map raw cosine similarity and cross-encoder score to an intuitive 0-1 confidence scale."""
    faiss_conf = 1.0 / (1.0 + math.exp(-16 * (raw_score - 0.10)))
    if ce_score is not None:
        # CrossEncoder MS-MARCO score: > 0 means relevant, > 2 means strong match
        ce_conf = 1.0 / (1.0 + math.exp(-0.8 * ce_score))
        return max(faiss_conf, ce_conf)
    return faiss_conf


# ---------------------------------------------------------------------------
# VectorStore with hybrid search
# ---------------------------------------------------------------------------
class VectorStore:
    """FAISS index + BM25 index with Reciprocal Rank Fusion."""

    def __init__(self, document_id: str):
        self.document_id = document_id
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Chunk] = []
        self.bm25: Optional[BM25Store] = None

    @property
    def _index_path(self) -> Path:
        return settings.index_dir / f"{self.document_id}.faiss"

    @property
    def _meta_path(self) -> Path:
        return settings.index_dir / f"{self.document_id}.meta.pkl"

    # -- build ---------------------------------------------------------------
    def build(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        vectors = embed_texts([c.text for c in chunks])
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)
        # Build BM25 alongside
        self.bm25 = BM25Store(self.document_id)
        self.bm25.build(chunks)
        self._persist()

    def _persist(self) -> None:
        faiss.write_index(self.index, str(self._index_path))
        with open(self._meta_path, "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self) -> bool:
        if not self._index_path.exists() or not self._meta_path.exists():
            return False
        self.index = faiss.read_index(str(self._index_path))
        with open(self._meta_path, "rb") as f:
            self.chunks = pickle.load(f)
        # Load BM25
        self.bm25 = BM25Store(self.document_id)
        if not self.bm25.load():
            self.bm25 = None
        return True

    # -- FAISS-only search ---------------------------------------------------
    def _faiss_search(self, query: str, top_k: int) -> List[Tuple[Chunk, float]]:
        query_vec = embed_texts([query])
        scores, indices = self.index.search(query_vec, min(top_k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    # -- Hybrid search with RRF ----------------------------------------------
    def search(self, query: str, top_k: int = None) -> List[Tuple[Chunk, float]]:
        top_k = top_k or settings.retrieval_top_k
        k = settings.rrf_k

        # FAISS results
        faiss_results = self._faiss_search(query, top_k)

        # BM25 results
        bm25_results = []
        if self.bm25:
            bm25_results = self.bm25.search(query, top_k)

        if not bm25_results:
            return faiss_results[:top_k]

        # Reciprocal Rank Fusion
        rrf_scores: Dict[int, float] = {}
        chunk_map: Dict[int, Chunk] = {}

        for rank, (chunk, _score) in enumerate(faiss_results):
            rrf_scores[chunk.chunk_index] = rrf_scores.get(chunk.chunk_index, 0) + 1.0 / (k + rank + 1)
            chunk_map[chunk.chunk_index] = chunk

        for rank, (chunk, _score) in enumerate(bm25_results):
            rrf_scores[chunk.chunk_index] = rrf_scores.get(chunk.chunk_index, 0) + 1.0 / (k + rank + 1)
            chunk_map[chunk.chunk_index] = chunk

        # Sort by RRF score descending
        sorted_ids = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)
        return [(chunk_map[i], rrf_scores[i]) for i in sorted_ids[:top_k]]


# ---------------------------------------------------------------------------
# Cross-encoder re-ranking
# ---------------------------------------------------------------------------
def rerank(query: str, candidates: List[Tuple[Chunk, float]], top_k: int = None) -> List[Tuple[Chunk, float]]:
    """Re-score candidates with a cross-encoder for higher precision."""
    top_k = top_k or settings.top_k
    if not candidates:
        return []
    model = get_reranker()
    pairs = [(query, c.text) for c, _ in candidates]
    scores = model.predict(pairs)
    scored = [(candidates[i][0], float(scores[i])) for i in range(len(candidates))]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------------------
# LLM generation
# ---------------------------------------------------------------------------
def generate_answer(question: str, retrieved, history: list = None) -> str:
    """Call Gemini with retrieved context. Supports multi-turn via history."""
    if not settings.gemini_api_key:
        return (
            "[No GEMINI_API_KEY set — showing retrieved context only.]\n\n"
            + "\n\n".join(f"(p.{c.page}) {c.text}" for c, _ in retrieved)
        )

    context_block = "\n\n".join(
        f"[Excerpt from {c.filename or 'document'} — page {c.page}]\n{c.text}"
        for c, _ in retrieved
    )

    # Build messages
    messages = []
    if history:
        for msg in history:
            role = msg.get("role", msg.role if hasattr(msg, "role") else "user")
            content = msg.get("content", msg.content if hasattr(msg, "content") else "")
            messages.append({"role": role, "parts": [{"text": content}]})

    user_message = f"Context:\n{context_block}\n\nQuestion: {question}"
    messages.append({"role": "user", "parts": [{"text": user_message}]})

    client = genai.Client(api_key=settings.gemini_api_key)
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=messages,
        config=genai.types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=800,
        ),
    )
    return response.text


# ---------------------------------------------------------------------------
# Main answer pipeline
# ---------------------------------------------------------------------------
def answer_question(store: VectorStore, question: str, history: list = None):
    """
    Full pipeline: hybrid search -> rerank -> confidence check -> generate.
    Returns (answer, confidence, is_fallback, citations).
    """
    # 1. FAISS similarity score
    faiss_hits = store._faiss_search(question, top_k=1)
    raw_sim = faiss_hits[0][1] if faiss_hits else 0.0

    # 2. Hybrid search (wide retrieval: FAISS + BM25 + RRF)
    candidates = store.search(question, top_k=settings.retrieval_top_k)

    if not candidates:
        return (
            "I couldn't find any relevant content in the uploaded document.",
            0.0, True, []
        )

    # 3. Cross-encoder re-ranking (narrow to top_k)
    ce_top_score = None
    try:
        reranked = rerank(question, candidates, top_k=settings.top_k)
        if reranked:
            ce_top_score = reranked[0][1]
    except Exception:
        # Fallback to un-reranked if cross-encoder fails
        reranked = candidates[:settings.top_k]

    # 4. Compute confidence using FAISS similarity + Cross-Encoder re-rank score
    norm_confidence = _normalize_confidence(raw_sim, ce_top_score)

    # 4. Confidence check against threshold
    if norm_confidence < settings.confidence_threshold:
        fallback = (
            "I couldn't find a confident answer to this in the uploaded document. "
            "Try rephrasing, or check that the question relates to the document's content."
        )
        citations = [
            {
                "page": c.page, "snippet": c.text[:200],
                "score": round(norm_confidence, 2),
                "document_id": c.document_id, "filename": c.filename,
            }
            for c, _s in reranked[:2]
        ]
        return fallback, norm_confidence, True, citations

    # 5. Generate grounded answer via LLM
    answer = generate_answer(question, reranked, history)
    citations = [
        {
            "page": c.page, "snippet": c.text[:200],
            "score": round(norm_confidence, 2),
            "document_id": c.document_id, "filename": c.filename,
        }
        for c, _s in reranked
    ]
    return answer, norm_confidence, False, citations


def answer_all_documents(stores: Dict[str, VectorStore], question: str, history: list = None):
    """
    Search across ALL uploaded vector stores, ensure document diversity in candidate selection,
    re-rank candidates, and generate a multi-document answer citing all relevant sources.
    """
    if not stores:
        return "No documents uploaded yet.", 0.0, True, []

    doc_candidates: Dict[str, List[Tuple[Chunk, float]]] = {}
    max_sim = 0.0

    # 1. Search top candidates FROM EACH STORE independently
    for doc_id, store in stores.items():
        faiss_hits = store._faiss_search(question, top_k=1)
        if faiss_hits:
            max_sim = max(max_sim, faiss_hits[0][1])
        
        cands = store.search(question, top_k=settings.retrieval_top_k)
        if cands:
            # Re-rank within this document to get its best 2-3 chunks
            try:
                doc_reranked = rerank(question, cands, top_k=3)
            except Exception:
                doc_reranked = cands[:3]
            doc_candidates[doc_id] = doc_reranked

    if not doc_candidates:
        return "I couldn't find any relevant content across the uploaded documents.", 0.0, True, []

    # 2. Flatten document-diverse candidates
    diverse_candidates: List[Tuple[Chunk, float]] = []
    for cands_list in doc_candidates.values():
        diverse_candidates.extend(cands_list)

    # 3. Global re-ranking over diverse candidates (up to top 8 total)
    ce_top_score = None
    try:
        reranked = rerank(question, diverse_candidates, top_k=min(8, len(diverse_candidates)))
        if reranked:
            ce_top_score = reranked[0][1]
    except Exception:
        diverse_candidates.sort(key=lambda x: x[1], reverse=True)
        reranked = diverse_candidates[:min(8, len(diverse_candidates))]

    norm_confidence = _normalize_confidence(max_sim, ce_top_score)

    if norm_confidence < settings.confidence_threshold:
        fallback = (
            "I couldn't find a confident answer across the uploaded documents. "
            "Try rephrasing, or check that the question relates to the document contents."
        )
        citations = [
            {
                "page": c.page, "snippet": c.text[:200],
                "score": round(norm_confidence, 2),
                "document_id": c.document_id, "filename": c.filename,
            }
            for c, _s in reranked[:2]
        ]
        return fallback, norm_confidence, True, citations

    # 4. Multi-document prompt hint
    multi_doc_hint = (
        "\n\n[SYSTEM INSTRUCTION FOR MULTI-DOCUMENT QUERY: The excerpts above come from MULTIPLE uploaded documents. "
        "Summarize the answer by referencing facts from EACH document present in the context. "
        "Explicitly mention the filename or document for each finding.]"
    )
    answer = generate_answer(question + multi_doc_hint, reranked, history)

    citations = [
        {
            "page": c.page, "snippet": c.text[:200],
            "score": round(norm_confidence, 2),
            "document_id": c.document_id, "filename": c.filename,
        }
        for c, _s in reranked
    ]
    return answer, norm_confidence, False, citations


