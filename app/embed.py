"""Embedding service backed by sentence-transformers."""

import structlog
from sentence_transformers import SentenceTransformer

from .chunking import Chunk, chunk_text
from .config import Settings

log = structlog.get_logger(__name__)


class EmbeddingService:
    def __init__(self, config: Settings) -> None:
        self.config = config
        log.info("loading_embedding_model", model=config.embedding_model)
        self.model = SentenceTransformer(config.embedding_model)

    def embed_text(self, text: str) -> list[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(texts, normalize_embeddings=True, batch_size=32)
        return [v.tolist() for v in vectors]

    def chunk_text(
        self,
        text: str,
        chunk_size: int | None = None,
        overlap: int | None = None,
    ) -> list[Chunk]:
        chunks = chunk_text(
            text,
            chunk_size or self.config.chunk_size,
            self.config.chunk_overlap if overlap is None else overlap,
        )
        log.info("chunked_text", chars=len(text), chunks=len(chunks))
        return chunks
