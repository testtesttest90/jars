"""Application settings, loaded from environment variables.

Required variables raise at startup so misconfiguration fails fast
instead of surfacing as a confusing runtime error later.
"""

import os

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    pass


def _required(name: str) -> str:
    value = os.getenv(name)
    if value is None or value == "":
        raise ConfigError(f"Missing required environment variable: {name}")
    return value


class Settings:
    def __init__(self) -> None:
        # MinIO
        self.minio_endpoint: str = os.getenv("MINIO_ENDPOINT", "http://localhost:9100")
        self.minio_access_key: str = _required("MINIO_ROOT_USER")
        self.minio_secret_key: str = _required("MINIO_ROOT_PASSWORD")
        self.minio_bucket: str = os.getenv("MINIO_BUCKET", "rag-documents")

        # PostgreSQL
        self.postgres_dsn: str = _required("POSTGRES_DSN")

        # ChromaDB
        self.chroma_host: str = os.getenv("CHROMA_HOST", "localhost")
        self.chroma_port: int = int(os.getenv("CHROMA_PORT", "8200"))
        self.chroma_collection: str = os.getenv("CHROMA_COLLECTION", "rag_chunks")

        # Ollama
        self.ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

        # Embedding / chunking
        self.embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self.chunk_size: int = int(os.getenv("CHUNK_SIZE", "512"))
        self.chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "64"))
        self.top_k: int = int(os.getenv("TOP_K", "5"))


_settings: Settings | None = None


def get_settings() -> Settings:
    """Lazily build the global Settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
