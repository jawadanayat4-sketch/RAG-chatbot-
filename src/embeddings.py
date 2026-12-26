from __future__ import annotations
import hashlib
import math
import re

class HashEmbedder:
    """Small deterministic fallback embedder for demos and offline operation."""
    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    def __call__(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

class SentenceTransformerEmbedder:
    """Real local semantic embeddings using sentence-transformers."""
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install sentence-transformers first: pip install sentence-transformers"
            ) from exc
        self.model = SentenceTransformer(model_name)

    def __call__(self, text: str) -> list[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()
