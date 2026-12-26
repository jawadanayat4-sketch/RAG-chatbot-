from __future__ import annotations
import json
from pathlib import Path
from src.io_utils import load_documents
from src.embeddings import SentenceTransformerEmbedder
from src.rag import retrieve, answer
from src.llm import OllamaLLM

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "evaluation" / "questions.json"

def run_setting(embedder, size: int, overlap: int):
    index = load_documents(ROOT / "documents", size=size, overlap=overlap)
    rows = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    answerable = [row for row in rows if row["answerable"]]
    hits = 0
    for row in answerable:
        top_hits = retrieve(row["question"], index, embedder, k=3, min_score=0.20)
        if any(hit.chunk.source == row["source"] for hit in top_hits):
            hits += 1
    unanswerable = [row for row in rows if not row["answerable"]]
    llm = OllamaLLM()
    refused = 0
    for row in unanswerable:
        result = answer(row["question"], index, embedder, llm, k=3, min_score=0.35)
        if result.text.strip().lower() == "i don't know":
            refused += 1
    return {
        "chunk_size": size,
        "overlap": overlap,
        "answerable_hit_rate_at_3": f"{hits}/{len(answerable)} ({hits/len(answerable)*100:.1f}%)",
        "unanswerable_refusals": f"{refused}/{len(unanswerable)}"
    }

if __name__ == "__main__":
    embedder = SentenceTransformerEmbedder()
    print("Setting 1:", run_setting(embedder, 500, 75))
    print("Setting 2:", run_setting(embedder, 800, 120))
