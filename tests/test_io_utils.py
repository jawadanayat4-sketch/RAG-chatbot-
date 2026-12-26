
import pytest

from src.io_utils import load_documents


def test_load_txt_document(tmp_path):
    file = tmp_path / "notes.txt"
    file.write_text("Python is a programming language.", encoding="utf-8")

    chunks = load_documents(tmp_path)

    assert len(chunks) == 1
    assert chunks[0].source == "notes.txt"
    assert "Python" in chunks[0].text
    assert chunks[0].order == 0


def test_load_markdown_document(tmp_path):
    file = tmp_path / "notes.md"
    file.write_text("# RAG\nRetrieval Augmented Generation.", encoding="utf-8")

    chunks = load_documents(tmp_path)

    assert len(chunks) == 1
    assert chunks[0].source == "notes.md"


def test_unsupported_files_are_ignored(tmp_path):
    (tmp_path / "notes.pdf").write_text("PDF content", encoding="utf-8")
    (tmp_path / "notes.docx").write_text("DOCX content", encoding="utf-8")

    chunks = load_documents(tmp_path)

    assert chunks == []


def test_missing_folder_raises_error(tmp_path):
    missing = tmp_path / "not_found"

    with pytest.raises(FileNotFoundError):
        load_documents(missing)


def test_documents_are_loaded_in_sorted_order(tmp_path):
    (tmp_path / "zebra.txt").write_text("Zebra", encoding="utf-8")
    (tmp_path / "apple.txt").write_text("Apple", encoding="utf-8")

    chunks = load_documents(tmp_path)

    assert [chunk.source for chunk in chunks] == [
        "apple.txt",
        "zebra.txt"
    ]
