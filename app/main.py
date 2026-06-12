"""FastAPI application wiring all services together."""

import time
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .database import Database
from .embed import EmbeddingService
from .generate import GenerationService
from .ingest import IngestPipeline
from .minio_store import MinIOStore
from .models import (
    BatchIngestResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    IngestRunInfo,
    PendingDocumentsResponse,
    QueryRequest,
    QueryResponse,
)
from .retrieve import RetrievalService

log = structlog.get_logger(__name__)

services: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = get_settings()
    db = Database(config)
    db.create_schema()
    store = MinIOStore(config)
    embedder = EmbeddingService(config)
    services["config"] = config
    services["db"] = db
    services["store"] = store
    services["embedder"] = embedder
    services["pipeline"] = IngestPipeline(config, store, db, embedder)
    services["retrieval"] = RetrievalService(config, embedder)
    services["generation"] = GenerationService(config)
    log.info("services_ready")
    yield
    services.clear()


app = FastAPI(title="jars", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    minio_ok = services["store"].ping()
    pg_ok = services["db"].ping()
    chroma_ok = services["retrieval"].ping()
    ollama_ok = services["generation"].ping()
    status = "ok" if all([minio_ok, pg_ok, chroma_ok]) else "degraded"
    return HealthResponse(
        status=status, minio=minio_ok, postgres=pg_ok, chromadb=chroma_ok, ollama=ollama_ok
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    pipeline: IngestPipeline = services["pipeline"]
    if not services["store"].document_exists(req.object_name):
        raise HTTPException(404, f"Object not found in raw/: {req.object_name}")
    try:
        result = pipeline.run_document(req.object_name)
    except Exception as exc:
        raise HTTPException(500, f"Ingestion failed: {exc}") from exc
    return IngestResponse(**result.__dict__)


@app.post("/ingest/all", response_model=BatchIngestResponse)
def ingest_all():
    pipeline: IngestPipeline = services["pipeline"]
    pending = pipeline.pending_documents()
    done = services["db"].completed_object_names()
    skipped = [k for k in services["store"].list_raw_documents() if k in done]
    ingested, failed = [], []
    for key in pending:
        try:
            result = pipeline.run_document(key)
            ingested.append(IngestResponse(**result.__dict__))
        except Exception:
            failed.append(key)
    return BatchIngestResponse(ingested=ingested, skipped=skipped, failed=failed)


@app.get("/ingest/pending", response_model=PendingDocumentsResponse)
def pending():
    return PendingDocumentsResponse(pending=services["pipeline"].pending_documents())


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    started = time.monotonic()
    retrieval: RetrievalService = services["retrieval"]
    generation: GenerationService = services["generation"]

    chunks = retrieval.search(req.question, req.top_k)
    if not chunks:
        raise HTTPException(404, "No documents in the knowledge base yet. Ingest first.")
    context = retrieval.format_context(chunks)
    sources = retrieval.format_sources(chunks)
    result = generation.answer(
        req.question, context, [s["object_name"] for s in sources]
    )
    elapsed_ms = int((time.monotonic() - started) * 1000)
    return QueryResponse(
        question=req.question,
        answer=result.answer,
        sources=sources,
        model=result.model,
        elapsed_ms=elapsed_ms,
    )


@app.get("/documents", response_model=list[IngestRunInfo])
def list_documents():
    return [IngestRunInfo(**r) for r in services["db"].list_runs()]


@app.get("/documents/{run_id}", response_model=IngestRunInfo)
def get_document(run_id: int):
    run = services["db"].get_run(run_id)
    if run is None:
        raise HTTPException(404, f"No ingest run with id {run_id}")
    return IngestRunInfo(**run)


@app.delete("/documents/{run_id}")
def delete_document(run_id: int):
    if not services["pipeline"].delete_document(run_id):
        raise HTTPException(404, f"No ingest run with id {run_id}")
    return {"deleted": run_id}
