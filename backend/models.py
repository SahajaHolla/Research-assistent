from typing import List, Optional

from pydantic import BaseModel


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    num_chunks: int
    num_pages: int


class QueryRequest(BaseModel):
    document_id: Optional[str] = None
    question: str


class Citation(BaseModel):
    page: int
    snippet: str
    score: float
    document_id: str = ""
    filename: str = ""


class QueryResponse(BaseModel):
    answer: str
    confidence: float
    is_fallback: bool
    citations: List[Citation]

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    document_id: Optional[str] = None
    question: str
    history: List[ChatMessage] = []

class ChatResponse(BaseModel):
    answer: str
    confidence: float
    is_fallback: bool
    citations: List[Citation]


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    num_chunks: int
    num_pages: int


class BenchmarkRequest(BaseModel):
    document_id: Optional[str] = None
    test_questions: Optional[List[str]] = None


class BenchmarkResultItem(BaseModel):
    question: str
    answer: str
    latency_ms: float
    confidence: float
    faithfulness: float
    answer_relevance: float
    context_precision: float
    reasoning: str


class BenchmarkResponse(BaseModel):
    document_id: Optional[str]
    total_evaluations: int
    mean_faithfulness: float
    mean_answer_relevance: float
    mean_context_precision: float
    mean_latency_ms: float
    results: List[BenchmarkResultItem]

