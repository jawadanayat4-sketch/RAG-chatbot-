import pytest
from src.rag import cosine

def test_identical_vectors_have_similarity_one():
    assert cosine([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)

def test_orthogonal_vectors_have_similarity_zero():
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

def test_zero_vector_returns_zero():
    assert cosine([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert cosine([1.0, 2.0], [0.0, 0.0]) == 0.0

def test_mismatched_vector_lengths_raise():
    with pytest.raises(ValueError):
        cosine([1.0], [1.0, 2.0])
