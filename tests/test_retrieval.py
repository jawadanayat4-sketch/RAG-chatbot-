import pytest
from src.models import Chunk
from src.rag import retrieve

def test_retrieve_sorts_best_first_and_limits_k(fake_embed, sample_index):
    hits = retrieve("both", sample_index, fake_embed, k=2, min_score=0.0)
    assert len(hits) == 2
    assert hits[0].chunk.source == "c.txt"

def test_retrieve_includes_exact_threshold(fake_embed):
    index = [Chunk("alpha", "exact.txt", 0)]
    hits = retrieve("alpha", index, fake_embed, k=3, min_score=1.0)
    assert len(hits) == 1

def test_retrieve_preserves_document_order_for_ties(fake_embed):
    index = [Chunk("alpha", "first.txt", 0), Chunk("alpha", "second.txt", 1)]
    hits = retrieve("alpha", index, fake_embed, k=3, min_score=1.0)
    assert [hit.chunk.source for hit in hits] == ["first.txt", "second.txt"]

def test_retrieve_excludes_below_threshold(fake_embed, sample_index):
    hits = retrieve("alpha", sample_index, fake_embed, k=3, min_score=0.9)
    assert all(hit.score >= 0.9 for hit in hits)

def test_nonpositive_k_returns_empty(fake_embed, sample_index):
    assert retrieve("alpha", sample_index, fake_embed, k=0) == []
