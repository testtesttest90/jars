"""Pydantic request/response models for the REST API."""

from datetime import datetime

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    minio: bool
    postgres: bool
    chromadb: bool
    ollama: bool


class IngestRequest(BaseModel):
    object_name: str = Field(..., description="Object key under raw/, e.g. raw/doc-001.txt")


class IngestResponse(BaseModel):
    run_id: int
    object_name: str
    chunk_count: int
    elapsed_ms: int
    status: str


class BatchIngestResponse(BaseModel):
    ingested: list[IngestResponse]
    skipped: list[str]
    failed: list[str]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int | None = Field(None, ge=1, le=50)


class Source(BaseModel):
    object_name: str
    chunk_index: int
    relevance_score: float
    excerpt: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    model: str
    elapsed_ms: int


class IngestRunInfo(BaseModel):
    id: int
    object_name: str
    status: str
    chunk_count: int
    elapsed_ms: int | None
    error: str | None
    created_at: datetime


class PendingDocumentsResponse(BaseModel):
    pending: list[str]
