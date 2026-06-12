.DEFAULT_GOAL := help
COMPOSE := docker compose
SERVICE ?= rag-api

help: ## Show all targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

up: ## Start all services
	@test -f .env || cp .env.example .env
	$(COMPOSE) up -d --build
	@echo "MinIO console : http://localhost:9101"
	@echo "Airflow UI    : http://localhost:8180 (admin/admin)"
	@echo "RAG API docs  : http://localhost:8100/docs"

down: ## Stop all services
	$(COMPOSE) down

restart: ## Restart services
	$(COMPOSE) restart

logs: ## Tail logs (SERVICE=name)
	$(COMPOSE) logs -f $(SERVICE)

shell: ## Bash into rag-api container
	$(COMPOSE) exec rag-api bash

setup: ## Create schema and collections (idempotent; also runs at API startup)
	$(COMPOSE) exec rag-api python -c "\
	from app.config import get_settings; \
	from app.database import Database; \
	import chromadb; \
	c = get_settings(); \
	Database(c).create_schema(); \
	chromadb.HttpClient(host=c.chroma_host, port=c.chroma_port).get_or_create_collection(c.chroma_collection, metadata={'hnsw:space':'cosine'}); \
	print('schema + collection ready')"

seed: ## Generate and upload synthetic documents (30 total)
	python scripts/document_seeder.py --count 10

ingest: ## Trigger Airflow ingestion DAG
	$(COMPOSE) exec airflow-webserver airflow dags trigger rag_ingestion_pipeline
	@echo "Watch progress at http://localhost:8180"

query: ## Launch interactive query CLI
	python scripts/query_cli.py

validate: ## Run Great Expectations validation
	python scripts/validate_documents.py --verbose

test: ## Run unit tests
	python -m pytest tests/

clean: ## Remove volumes and artifacts
	$(COMPOSE) down -v --remove-orphans
	find . -type d -name __pycache__ -exec rm -rf {} +

.PHONY: help up down restart logs shell setup seed ingest query validate test clean
