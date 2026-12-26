from pathlib import Path
import argparse
from .io_utils import load_documents
from .embeddings import SentenceTransformerEmbedder, HashEmbedder
from .llm import OllamaLLM, DemoLLM
from .rag import answer

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description="Local document question-answering RAG demo")
    parser.add_argument("question", nargs="?", help="Question to ask")
    parser.add_argument("--demo", action="store_true", help="Use deterministic hash embeddings and demo LLM")
    parser.add_argument("--model", default="llama3.2", help="Ollama model name")
    args = parser.parse_args()
    if not args.question:
        parser.error("Please provide a question in quotation marks.")
    docs = load_documents(ROOT / "documents")
    if not docs:
        raise SystemExit("No .txt/.md documents found in documents/")
    embedder = HashEmbedder() if args.demo else SentenceTransformerEmbedder()
    llm = DemoLLM() if args.demo else OllamaLLM(model=args.model)
    result = answer(args.question, docs, embedder, llm, k=3, min_score=0.20)
    print("\nANSWER\n======")
    print(result.text)
    print("\nSOURCES\n=======")
    print(", ".join(result.sources) if result.sources else "No sources retrieved")

if __name__ == "__main__":
    main()
