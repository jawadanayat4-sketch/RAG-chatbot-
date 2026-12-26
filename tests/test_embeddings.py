
import sys
from types import SimpleNamespace

import pytest

from src.embeddings import HashEmbedder, SentenceTransformerEmbedder


def test_hash_embedder_returns_correct_dimensions():
    embedder = HashEmbedder(dimensions=128)

    vector = embedder("Hello world")

    assert len(vector) == 128


def test_hash_embedder_returns_normalized_vector():
    embedder = HashEmbedder(dimensions=128)

    vector = embedder("Hello world")

    magnitude = sum(value ** 2 for value in vector) ** 0.5

    assert magnitude == pytest.approx(1.0)


def test_hash_embedder_empty_text_returns_zero_vector():
    embedder = HashEmbedder(dimensions=64)

    vector = embedder("")

    assert len(vector) == 64
    assert all(value == 0.0 for value in vector)


def test_hash_embedder_is_deterministic():
    embedder = HashEmbedder()

    assert embedder("hello world") == embedder("hello world")


def test_sentence_transformer_embedder(monkeypatch):
    class FakeModel:
        def encode(self, text, normalize_embeddings=True):
            assert text == "hello"
            assert normalize_embeddings is True
            return SimpleNamespace(
                tolist=lambda: [0.5, 0.5]
            )

    fake_module = SimpleNamespace(
        SentenceTransformer=lambda model_name: FakeModel()
    )

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        fake_module
    )

    embedder = SentenceTransformerEmbedder()

    assert embedder("hello") == [0.5, 0.5]


def test_sentence_transformer_missing_package(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        None
    )

    with pytest.raises(RuntimeError, match="Install sentence-transformers"):
        SentenceTransformerEmbedder()
