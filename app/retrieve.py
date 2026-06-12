"""Semantic retrieval from ChromaDB."""

from dataclasses import dataclass

import chromadb
import structlog

from .config import Settings
from .embed import EmbeddingService

log = structlog.get_logger(__name__)


@dataclass
class RetrievedChunk:
    text: str
    object_name: str
    chunk_index: int
    relevance_score: float
    chroma_id: str


class RetrievalService:
    def __init__(self, config: Settings, embedder: EmbeddingService) -> None:
        self.config = config
        self.embedder = embedder
        self.chroma = chromadb.HttpClient(host=config.chroma_host, port=config.chroma_port)
        self.collection = self.chroma.get_or_create_collection(
            name=config.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def ping(self) -> bool:
        try:
            self.chroma.heartbeat()
            return True
        except Exception:
            return False

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        top_k = top_k or self.config.top_k
        vector = self.embedder.embed_text(query)
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        chunks: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            chunks.append(
                RetrievedChunk(
                    text=doc,
                    object_name=meta.get("object_name", "unknown"),
                    chunk_index=int(meta.get("chunk_index", -1)),
                    relevance_score=round(1.0 - dist, 4),
                    chroma_id=cid,
                )
            )
        log.info("search_done", query=query[:80], results=len(chunks))
        return chunks

    @staticmethod
    def format_context(chunks: list[RetrievedChunk]) -> str:
        parts = []
        for i, c in enumerate(chunks, 1):
            parts.append(f"[Source {i}: {c.object_name} (chunk {c.chunk_index})]\n{c.text}")
        return "\n\n".join(parts)

    @staticmethod
    def format_sources(chunks: list[RetrievedChunk]) -> list[dict]:
        return [
            {
                "object_name": c.object_name,
                "chunk_index": c.chunk_index,
                "relevance_score": c.relevance_score,
                "excerpt": c.text[:200],
            }
            for c in chunks
        ]
