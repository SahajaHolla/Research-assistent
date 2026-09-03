"""
PDF text extraction and chunking.

Chunks are produced with overlap so that answers spanning a chunk boundary
aren't lost, and each chunk keeps track of the page number it came from so
answers can cite a source page later.
"""
from dataclasses import dataclass
from typing import List

from pypdf import PdfReader

from config import settings


@dataclass
class Chunk:
    text: str
    page: int
    chunk_index: int
    document_id: str = ""
    filename: str = ""


def extract_pages(pdf_path: str) -> List[str]:
    """Return a list of page texts, index 0 = page 1."""
    reader = PdfReader(pdf_path)
    return [page.extract_text() or "" for page in reader.pages]


def _split_into_words(text: str) -> List[str]:
    return text.split()


def chunk_pages(
    pages: List[str],
    chunk_size: int = None,
    overlap: int = None,
) -> List[Chunk]:
    """
    Word-based chunking (a simple, dependency-free stand-in for token-based
    chunking — swap in a tokenizer-aware splitter such as tiktoken if you
    need exact token counts).
    """
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap

    chunks: List[Chunk] = []
    chunk_index = 0

    for page_num, page_text in enumerate(pages, start=1):
        words = _split_into_words(page_text)
        if not words:
            continue

        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_text = " ".join(words[start:end])
            if chunk_text.strip():
                chunks.append(Chunk(text=chunk_text, page=page_num, chunk_index=chunk_index))
                chunk_index += 1

            if end == len(words):
                break
            start = end - overlap  # step forward, keeping `overlap` words of context

    return chunks
