#!/usr/bin/env bash
# Pull the LLM used by the RAG platform. Runs on the HOST, not in Docker.
set -euo pipefail

MODEL="${OLLAMA_MODEL:-llama3.2:3b}"

if ! command -v ollama >/dev/null 2>&1; then
    echo "ERROR: ollama is not installed."
    echo "Install it from https://ollama.com/download and re-run this script."
    exit 1
fi

if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "WARNING: ollama server is not responding on port 11434."
    echo "Start it in another terminal with:  ollama serve"
    echo "Continuing anyway, 'ollama pull' may start the server itself."
fi

echo "Pulling ${MODEL} (~2.5 GB, this can take a while)..."
ollama pull "${MODEL}"

echo
echo "Done. Next steps:"
echo "  1. Keep 'ollama serve' running on this machine."
echo "  2. make up      # start the Docker stack"
echo "  3. make seed    # generate synthetic documents"
echo "  4. make ingest  # trigger the Airflow ingestion DAG"
echo "  5. make query   # ask questions interactively"
