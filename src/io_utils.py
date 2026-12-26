from pathlib import Path
from .models import Chunk
from .rag import chunk_text

SUPPORTED = {".txt", ".md"}

def load_documents(folder: str | Path, size: int = 700, overlap: int = 100) -> list[Chunk]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Documents folder not found: {root}")
    chunks = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            content = path.read_text(encoding="utf-8")
            for order, part in enumerate(chunk_text(content, size, overlap)):
                chunks.append(Chunk(text=part, source=path.name, order=order))
    return chunks
