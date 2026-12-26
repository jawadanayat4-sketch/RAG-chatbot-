from dataclasses import dataclass
from typing import Sequence

@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    order: int

@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[str]
    hits: list[Hit]
