
import sys
from types import SimpleNamespace

import pytest

from src import main as main_module


def test_main_demo_mode(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--demo", "What is Python?"]
    )

    monkeypatch.setattr(
        main_module,
        "load_documents",
        lambda folder: ["fake document"]
    )

    monkeypatch.setattr(
        main_module,
        "HashEmbedder",
        lambda: "fake embedder"
    )

    monkeypatch.setattr(
        main_module,
        "DemoLLM",
        lambda: "fake llm"
    )

    monkeypatch.setattr(
        main_module,
        "answer",
        lambda *args, **kwargs: SimpleNamespace(
            text="Python is a programming language.",
            sources=["python.txt"]
        )
    )

    main_module.main()

    output = capsys.readouterr().out

    assert "Python is a programming language." in output
    assert "python.txt" in output


def test_main_without_question(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])

    with pytest.raises(SystemExit):
        main_module.main()


def test_main_without_documents(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--demo", "What is Python?"]
    )

    monkeypatch.setattr(
        main_module,
        "load_documents",
        lambda folder: []
    )

    with pytest.raises(SystemExit, match="No .txt/.md documents found"):
        main_module.main()


def test_main_real_mode(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--model", "llama3.2", "Explain RAG"]
    )

    monkeypatch.setattr(
        main_module,
        "load_documents",
        lambda folder: ["fake document"]
    )

    monkeypatch.setattr(
        main_module,
        "SentenceTransformerEmbedder",
        lambda: "real embedder"
    )

    monkeypatch.setattr(
        main_module,
        "OllamaLLM",
        lambda model: f"LLM: {model}"
    )

    monkeypatch.setattr(
        main_module,
        "answer",
        lambda *args, **kwargs: SimpleNamespace(
            text="RAG combines retrieval and generation.",
            sources=[]
        )
    )

    main_module.main()

    output = capsys.readouterr().out

    assert "RAG combines retrieval and generation." in output
    assert "No sources retrieved" in output


def test_main_uses_custom_model(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--model", "custom-model", "Explain AI"]
    )

    monkeypatch.setattr(
        main_module,
        "load_documents",
        lambda folder: ["fake document"]
    )

    monkeypatch.setattr(
        main_module,
        "SentenceTransformerEmbedder",
        lambda: "embedder"
    )

    received = {}

    def fake_llm(model):
        received["model"] = model
        return "fake llm"

    monkeypatch.setattr(main_module, "OllamaLLM", fake_llm)

    monkeypatch.setattr(
        main_module,
        "answer",
        lambda *args, **kwargs: SimpleNamespace(
            text="AI answer",
            sources=["ai.txt"]
        )
    )

    main_module.main()

    assert received["model"] == "custom-model"