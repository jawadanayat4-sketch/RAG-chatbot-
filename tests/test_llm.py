
import json
from unittest.mock import patch

import pytest
from urllib.error import URLError

from src.llm import OllamaLLM, DemoLLM


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return json.dumps(self.data).encode("utf-8")


def test_demo_llm_returns_demo_message():
    llm = DemoLLM()

    result = llm("What is Python?")

    assert "DEMO MODE" in result
    assert "What is Python?" in result


def test_ollama_returns_response():
    llm = OllamaLLM()

    with patch(
        "src.llm.urlopen",
        return_value=FakeResponse({"response": "Python is a language"})
    ):
        result = llm("Explain Python")

    assert result == "Python is a language"


def test_ollama_missing_response_returns_fallback():
    llm = OllamaLLM()

    with patch(
        "src.llm.urlopen",
        return_value=FakeResponse({})
    ):
        result = llm("Explain Python")

    assert result == "I don't know"


def test_ollama_connection_error():
    llm = OllamaLLM()

    with patch(
        "src.llm.urlopen",
        side_effect=URLError("Connection refused")
    ):
        with pytest.raises(RuntimeError, match="Could not reach Ollama"):
            llm("Explain Python")


def test_ollama_removes_trailing_slash_from_host():
    llm = OllamaLLM(host="http://localhost:11434/")

    assert llm.host == "http://localhost:11434"


def test_ollama_sends_correct_request():
    llm = OllamaLLM(model="llama3.2")

    with patch(
        "src.llm.urlopen",
        return_value=FakeResponse({"response": "OK"})
    ) as mock_urlopen:

        llm("Test prompt")

        request = mock_urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))

    assert request.full_url == "http://localhost:11434/api/generate"
    assert payload["model"] == "llama3.2"
    assert payload["prompt"] == "Test prompt"
    assert payload["stream"] is False
