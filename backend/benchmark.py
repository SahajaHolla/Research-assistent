"""
CLI script to run automated RAG evaluation benchmarks.

Usage:
    C:\\rpa-venv\\Scripts\\python.exe backend/benchmark.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import time
from rag import VectorStore, answer_question, answer_all_documents
from evaluator import evaluate_rag_triplet
from config import settings


TEST_SUITE = [
    "What is the main topic and purpose of the document?",
    "What specific methodologies, architectures, or frameworks are described?",
    "What are the key technical skills, requirements, or findings outlined?",
]


def run_benchmark():
    print("=" * 60)
    print("RUNNING AUTOMATED RAG BENCHMARK & EVALUATION")
    print("=" * 60)

    # Scan data/index
    index_files = list(settings.index_dir.glob("*.faiss"))
    if not index_files:
        print("No indexed documents found in data/index/. Please upload a document first.")
        return

    stores = {}
    for f in index_files:
        doc_id = f.stem
        store = VectorStore(doc_id)
        if store.load():
            stores[doc_id] = store

    print(f"Loaded {len(stores)} document index(es) for benchmark evaluation.\n")

    results = []
    for q in TEST_SUITE:
        print(f"Question: '{q}'")
        t0 = time.time()
        answer, confidence, is_fallback, citations = answer_all_documents(stores, q)
        latency = (time.time() - t0) * 1000.0

        snippets = [c["snippet"] for c in citations]
        scores = evaluate_rag_triplet(q, snippets, answer)

        item = {
            "question": q,
            "answer": answer[:120] + "..." if len(answer) > 120 else answer,
            "latency_ms": round(latency, 2),
            "confidence": round(confidence, 2),
            "faithfulness": round(scores["faithfulness"], 2),
            "answer_relevance": round(scores["answer_relevance"], 2),
            "context_precision": round(scores["context_precision"], 2),
            "reasoning": scores["reasoning"],
        }
        results.append(item)
        print(f"   -> Faithfulness: {item['faithfulness']} | Relevance: {item['answer_relevance']} | Precision: {item['context_precision']} | Latency: {item['latency_ms']}ms\n")

    n = len(results)
    avg_faith = sum(r["faithfulness"] for r in results) / n
    avg_rel = sum(r["answer_relevance"] for r in results) / n
    avg_prec = sum(r["context_precision"] for r in results) / n
    avg_lat = sum(r["latency_ms"] for r in results) / n

    print("=" * 60)
    print("AGGREGATE RAG BENCHMARK SCORECARD")
    print("=" * 60)
    print(f"* Total Evaluated Queries : {n}")
    print(f"* Mean Faithfulness       : {avg_faith:.2f} / 1.00  (Grounding in Context)")
    print(f"* Mean Answer Relevance   : {avg_rel:.2f} / 1.00  (Addressing Question)")
    print(f"* Mean Context Precision  : {avg_prec:.2f} / 1.00  (Retrieval Accuracy)")
    print(f"* Mean Latency            : {avg_lat:.2f} ms")
    print("=" * 60)



if __name__ == "__main__":
    run_benchmark()
