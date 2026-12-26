from __future__ import annotations
from typing import Callable, Sequence
from .models import Chunk, Hit, Answer

def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into character-sized chunks with shared overlap."""
    if size <= 0:
        raise ValueError("size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    if not text:
        return []
    step = size - overlap
    chunks = [text[start:start + size] for start in range(0, len(text), step)]
    # Remove any chunk that is wholly contained in the preceding chunk.
    result = []
    for chunk in chunks:
        if result and chunk and chunk in result[-1]:
            continue
        result.append(chunk)
    return result

def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity; zero vectors produce 0.0."""
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)

def retrieve(query, index, embed, k=3, min_score=0.3) -> list[Hit]:
    """Return up to k qualifying chunks, highest score first; ties keep index order."""
    if k <= 0:
        return []
    query_vector = embed(query)
    scored = []
    for position, chunk in enumerate(index):
        vector = embed(chunk.text)
        score = cosine(query_vector, vector)
        if score >= min_score:
            scored.append((position, Hit(chunk=chunk, score=score)))
    scored.sort(key=lambda item: (-item[1].score, item[0]))
    return [hit for _, hit in scored[:k]]

def build_prompt(question: str, hits: list[Hit]) -> str:
    """Build a source-labelled prompt that restricts answers to retrieved chunks."""
    passages = []
    for number, hit in enumerate(hits, start=1):
        passages.append(
            f"[Passage {number} | Source: {hit.chunk.source}]\n{hit.chunk.text}"
        )
    context = "\n\n".join(passages)
    return (
        "Answer the question using ONLY the source passages below. "
        "If the passages do not contain the answer, say you do not know. "
        "Do not use outside knowledge. Cite the source file names in your answer.\n\n"
        f"Question: {question}\n\n"
        f"Source passages:\n{context}"
    )

def answer(question, index, embed, llm, k=3, min_score=0.3) -> Answer:
    hits = retrieve(question, index, embed, k=k, min_score=min_score)
    if not hits:
        return Answer(text="I don't know", sources=[], hits=[])
    prompt = build_prompt(question, hits)
    response = llm(prompt)
    sources = list(dict.fromkeys(hit.chunk.source for hit in hits))
    return Answer(text=str(response), sources=sources, hits=hits)
