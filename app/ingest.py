"""Ingestion pipeline: raw document in MinIO to vectors in Chroma plus lineage in Postgres."""

import io
import time
import uuid
from dataclasses import dataclass

import chromadb
import structlog
from pypdf import PdfReader

from .config import Settings
from .database import Database
from .embed import EmbeddingService
from .minio_store import MinIOStore

log = structlog.get_logger(__name__)


@dataclass
class IngestResult:
    run_id: int
    object_name: str
    chunk_count: int
    elapsed_ms: int
    status: str


class IngestPipeline:
    def __init__(
        self,
        config: Settings,
        store: MinIOStore,
        db: Database,
        embedder: EmbeddingService,
    ) -> None:
        self.config = config
        self.store = store
        self.db = db
        self.embedder = embedder
        self.chroma = chromadb.HttpClient(host=config.chroma_host, port=config.chroma_port)
        self.collection = self.chroma.get_or_create_collection(
            name=config.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def run_document(self, object_name: str) -> IngestResult:
        started = time.monotonic()
        raw = self.store.download_document(object_name)
        text = self._extract_text(object_name, raw)
        run_id = self.db.create_run(object_name)
        log.info("ingest_started", run_id=run_id, object_name=object_name)
        try:
            chunks = self.embedder.chunk_text(text)
            if not chunks:
                raise ValueError(f"No text extracted from {object_name}")
            vectors = self.embedder.embed_batch([c.text for c in chunks])
            chroma_ids = [f"{run_id}-{uuid.uuid4().hex[:8]}-{c.index}" for c in chunks]
            self.collection.upsert(
                ids=chroma_ids,
                embeddings=vectors,
                documents=[c.text for c in chunks],
                metadatas=[
                    {
                        "object_name": object_name,
                        "chunk_index": c.index,
                        "char_start": c.char_start,
                        "run_id": run_id,
                    }
                    for c in chunks
                ],
            )
            self.db.insert_chunks(
                run_id,
                object_name,
                [
                    {
                        "index": c.index,
                        "char_start": c.char_start,
                        "text": c.text,
                        "chroma_id": cid,
                    }
                    for c, cid in zip(chunks, chroma_ids)
                ],
            )
            self.store.mark_processed(object_name)
            elapsed_ms = int((time.monotonic() - started) * 1000)
            self.store.upload_metadata(
                object_name,
                {
                    "run_id": run_id,
                    "object_name": object_name,
                    "chunk_count": len(chunks),
                    "embedding_model": self.config.embedding_model,
                    "elapsed_ms": elapsed_ms,
                },
            )
            self.db.finish_run(run_id, len(chunks), elapsed_ms)
            log.info("ingest_completed", run_id=run_id, chunks=len(chunks), elapsed_ms=elapsed_ms)
            return IngestResult(run_id, object_name, len(chunks), elapsed_ms, "completed")
        except Exception as exc:
            self.db.fail_run(run_id, str(exc))
            log.error("ingest_failed", run_id=run_id, object_name=object_name, error=str(exc))
            raise

    def pending_documents(self) -> list[str]:
        done = self.db.completed_object_names()
        return [k for k in self.store.list_raw_documents() if k not in done]

    def delete_document(self, run_id: int) -> bool:
        run = self.db.get_run(run_id)
        if run is None:
            return False
        ids = self.db.chroma_ids_for_run(run_id)
        if ids:
            self.collection.delete(ids=ids)
        self.db.delete_run(run_id)
        log.info("deleted_run", run_id=run_id, vectors_removed=len(ids))
        return True

    @staticmethod
    def _extract_text(object_name: str, raw: bytes) -> str:
        lower = object_name.lower()
        if lower.endswith(".pdf"):
            try:
                reader = PdfReader(io.BytesIO(raw))
                return "\n".join(page.extract_text() or "" for page in reader.pages)
            except Exception as exc:
                raise ValueError(f"Failed to parse PDF {object_name}: {exc}") from exc
        if lower.endswith((".txt", ".md")):
            return raw.decode("utf-8", errors="replace")
        raise ValueError(f"Unsupported file type: {object_name} (use .pdf, .txt or .md)")
