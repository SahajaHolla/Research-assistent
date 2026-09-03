import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root (one level up from backend/)
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.7-flash")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    rerank_model: str = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    top_k: int = int(os.getenv("TOP_K", "4"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "15"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.35"))

    data_dir: Path = (Path(__file__).resolve().parent.parent / "data").resolve()
    uploads_dir: Path = data_dir / "uploads"
    index_dir: Path = data_dir / "index"



settings = Settings()
settings.uploads_dir.mkdir(parents=True, exist_ok=True)
settings.index_dir.mkdir(parents=True, exist_ok=True)
