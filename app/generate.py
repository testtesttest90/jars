"""Answer generation via a local Ollama server."""

from dataclasses import dataclass

import httpx
import structlog

from .config import Settings

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are a knowledge-base assistant.
Answer the question using ONLY the provided context.
If the context does not contain the answer, say so plainly.
Cite sources by their bracketed labels, e.g. [Source 1]."""


@dataclass
class GenerationResult:
    answer: str
    model: str
    prompt_tokens: int
    completion_tokens: int


class GenerationService:
    def __init__(self, config: Settings) -> None:
        self.host = config.ollama_host.rstrip("/")
        self.model = config.ollama_model

    def ping(self) -> bool:
        try:
            r = httpx.get(f"{self.host}/api/tags", timeout=3)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def answer(self, question: str, context: str, sources_cited: list[str]) -> GenerationResult:
        if not self.ping():
            log.warning("ollama_unavailable", host=self.host)
            return GenerationResult(
                answer=(
                    "Ollama is not reachable, so no answer was generated. "
                    "Most relevant sources: " + ", ".join(sources_cited)
                ),
                model="unavailable",
                prompt_tokens=0,
                completion_tokens=0,
            )

        prompt = (
            f"SYSTEM:\n{SYSTEM_PROMPT}\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}\n\n"
            f"ANSWER:"
        )
        response = httpx.post(
            f"{self.host}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        result = GenerationResult(
            answer=data.get("response", "").strip(),
            model=data.get("model", self.model),
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
        )
        log.info(
            "generation_done",
            model=result.model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        )
        return result
