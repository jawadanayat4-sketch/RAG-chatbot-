import pytest
from src.models import Chunk

class FakeEmbedder:
    """Tiny deterministic vectors: known tokens map to fixed dimensions."""
    mapping = {
        "alpha": [1.0, 0.0],
        "beta": [0.0, 1.0],
        "both": [1.0, 1.0],
        "zero": [0.0, 0.0],
    }
    def __call__(self, text):
        key = text.strip().lower()
        return self.mapping.get(key, [0.0, 0.0])

class FakeLLM:
    def __init__(self, response="fake grounded answer"):
        self.response = response
        self.calls = 0
        self.last_prompt = None
    def __call__(self, prompt):
        self.calls += 1
        self.last_prompt = prompt
        return self.response

@pytest.fixture
def fake_embed():
    return FakeEmbedder()

@pytest.fixture
def sample_index():
    return [
        Chunk("alpha", "a.txt", 0),
        Chunk("beta", "b.txt", 0),
        Chunk("both", "c.txt", 0),
    ]
