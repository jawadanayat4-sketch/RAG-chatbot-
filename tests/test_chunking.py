import pytest
from src.rag import chunk_text

def test_empty_text_returns_empty_list():
    assert chunk_text("", 5, 1) == []

def test_chunks_respect_size_and_overlap():
    chunks = chunk_text("abcdefghij", 4, 1)
    assert chunks == ["abcd", "defg", "ghij"]
    assert all(len(part) <= 4 for part in chunks)

@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (4, -1), (4, 4), (4, 5)])
def test_invalid_chunk_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("abcdef", size, overlap)

def test_short_text_is_one_chunk():
    assert chunk_text("abc", 10, 2) == ["abc"]

def test_no_chunk_is_wholly_inside_previous():
    chunks = chunk_text("abcdefgh", 5, 2)
    for previous, current in zip(chunks, chunks[1:]):
        assert current not in previous
