import pickle
from typing import List, Tuple
from rank_bm25 import BM25Okapi
from config import settings
from ingest import Chunk

class BM25Store:
    def __init__(self, document_id: str):
        self.document_id = document_id
        self.index_path = settings.index_dir / f"{document_id}_bm25.pkl"
        self.chunks_path = settings.index_dir / f"{document_id}_chunks_bm25.pkl"
        self.bm25: BM25Okapi = None
        self.chunks: List[Chunk] = []

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()

    def build(self, chunks: List[Chunk]):
        self.chunks = chunks
        tokenized_corpus = [self._tokenize(chunk.text) for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self._persist()

    def _persist(self):
        with open(self.index_path, "wb") as f:
            pickle.dump(self.bm25, f)
        with open(self.chunks_path, "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self) -> bool:
        if not self.index_path.exists() or not self.chunks_path.exists():
            return False
        with open(self.index_path, "rb") as f:
            self.bm25 = pickle.load(f)
        with open(self.chunks_path, "rb") as f:
            self.chunks = pickle.load(f)
        return True

    def search(self, query: str, top_k: int) -> List[Tuple[Chunk, float]]:
        if not self.bm25:
            return []
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        chunk_scores = [(self.chunks[i], float(scores[i])) for i in range(len(self.chunks))]
        chunk_scores.sort(key=lambda x: x[1], reverse=True)
        return chunk_scores[:top_k]
