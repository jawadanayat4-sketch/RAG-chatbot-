from __future__ import annotations
import json
from urllib.request import Request, urlopen
from urllib.error import URLError

class OllamaLLM:
    """Optional local LLM adapter. Requires Ollama and a pulled chat model."""
    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434"):
        self.model = model
        self.host = host.rstrip("/")

    def __call__(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }).encode("utf-8")
        request = Request(
            f"{self.host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))
            return data.get("response", "I don't know")
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(
                "Could not reach Ollama. Start Ollama and run: ollama pull llama3.2"
            ) from exc

class DemoLLM:
    """Clearly-labelled demo responder; not a generative model."""
    def __call__(self, prompt: str) -> str:
        return (
            "DEMO MODE: The retrieved context is shown in the prompt. "
            "Connect Ollama for a generated answer.\n\n" + prompt
        )
