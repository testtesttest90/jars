# jars

Documents go in. Answers come out. Nothing leaves your machine.

jars is a retrieval-augmented generation platform built deliberately from
scratch: no LangChain, no OpenAI key, no managed vector service. Every moving
part is something you can read, break, and fix. I built it to understand what
the frameworks hide, and it turns out they hide quite a lot.

The pipeline is boring on purpose. Files land in an object store, an Airflow
DAG picks them up, text gets chunked on sentence boundaries, chunks get
embedded and indexed, and a small API answers questions by stuffing the most
relevant chunks into a local LLM's prompt. That's all RAG is. The interesting
part is making it survive retries, bad PDFs, and a dead LLM without falling
over.

## The moving parts

```mermaid
flowchart TB
    you([you])

    subgraph ingestion [ingestion path]
        direction LR
        minio[("MinIO<br>raw/ bucket")]
        dag["Airflow DAG"]
        pipe["IngestPipeline"]
        minio --> dag --> pipe
    end

    pg[("PostgreSQL<br>runs and chunk lineage:<br>what happened, when, to which file")]
    chroma[("ChromaDB<br>vectors:<br>what is semantically near what")]

    pipe -->|chunk rows| pg
    pipe -->|embeddings| chroma

    subgraph querying [query path]
        direction LR
        api["FastAPI /query"]
        ollama["Ollama<br>(on the host)"]
        api -->|context prompt| ollama
    end

    you -->|make seed| minio
    you -->|ask| api
    api <-->|embed question, fetch top-k| chroma
    ollama -->|answer with cited sources| you
```

Eight containers: `postgres`, `minio`, `minio-init` (one-shot), `chromadb`,
`airflow-init` (one-shot), `airflow-webserver`, `airflow-scheduler`, `rag-api`.
The LLM is the one thing that is not containerized: Ollama runs on the host
and the API reaches it through `host.docker.internal`. GPU access from inside
Docker is a problem for another day.

## Running it

You need Docker with the compose plugin, Python 3.11+, and
[Ollama](https://ollama.com) installed on the host.

```bash
cp .env.example .env
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

./ollama/pull_model.sh        # fetches llama3.2:3b, about 2.5 GB
ollama serve                  # leave running in a second terminal

make up                       # build and start all eight services
make seed                     # 30 synthetic docs: incidents, DQ reports, ADRs
make ingest                   # trigger the Airflow DAG
make query                    # interactive CLI, ask it about the incidents
```

The first start is slow: rag-api downloads the embedding model on boot, so its
healthcheck allows a two minute grace period. `docker compose ps` tells you
when everything is green.

Where things live once it's up:

| Service | Address | Credentials |
|---|---|---|
| API + Swagger | http://localhost:8100/docs | none |
| Airflow | http://localhost:8180 | admin / admin |
| MinIO console | http://localhost:9101 | minioadmin / minioadmin |
| ChromaDB | http://localhost:8200 | none |
| PostgreSQL | localhost:5450 | raguser / ragpass, db `ragdb` |

Ports are intentionally nonstandard so jars coexists with whatever else you
run on the usual 5432/8080/9000.

## What ingestion actually does

`IngestPipeline.run_document` in `app/ingest.py` is the heart of the system.
For each object in `raw/` it downloads the bytes, extracts text (pypdf for
PDFs, plain decode for txt/md), opens a run record in Postgres, chunks,
embeds, upserts vectors into Chroma, writes chunk rows with full lineage
(run id, character offset, chroma id), copies the object to `processed/`,
and closes the run. If anything throws, the run is marked `failed` with the
error, and nothing pretends otherwise.

Re-running is safe by construction: completed objects are skipped, Chroma
writes are upserts, and schema creation is `IF NOT EXISTS` everywhere. You
can trigger the DAG ten times and get the same database.

Chunking lives in `app/chunking.py` as pure functions with no ML imports,
which keeps it unit-testable in milliseconds. Sentences are packed into
chunks up to `CHUNK_SIZE` characters, and each chunk carries the trailing
sentences of its predecessor (about `CHUNK_OVERLAP` characters) so that a
fact straddling a boundary is still retrievable. A pathological sentence
longer than the chunk size gets hard-sliced rather than crashing.

## Decisions, and why

**Two databases instead of one.** Chroma answers "what is near this vector"
and nothing else. Postgres holds the audit trail: every chunk row links back
to an ingest run, an object name, and a character offset, so you can trace
any retrieved snippet to the exact byte range of the source file. pgvector
could merge the two, and exercise 12 invites you to try; I kept them apart
because the separation makes each store's job legible.

**The DAG drives the API over HTTP.** The Airflow workers never import
sentence-transformers. They call `rag-api` endpoints and pass the pending
list through XCom. This keeps the Airflow image stock, makes task boundaries
visible in the UI, and means a broken embedding dependency cannot take the
scheduler down with it.

**Degradation over failure.** If Ollama is down, `/query` still returns the
retrieved sources with a plain statement that no answer was generated. A
retrieval system that crashes when the generator is unavailable has its
priorities backwards.

**all-MiniLM-L6-v2.** 384 dimensions, runs fine on CPU, good enough for short
operational documents. Swappable via `EMBEDDING_MODEL`, but remember that
changing models means re-ingesting everything; vectors from different models
do not live in the same space.

## Keeping the data honest

`make validate` runs the Great Expectations suite in
`expectations/document_suite.json` against the `document_chunks` table:
exactly 8 columns, non-null keys, chunk lengths between 10 and 2000,
object names matching `^(raw|processed)/`, chunk indices in range. The DAG
runs the same checks as a gate before ingesting anything new, so bad rows
block the pipeline instead of quietly poisoning retrieval.

Unit tests cover the chunker (`make test`). CI lints with ruff, runs the
tests, and validates the compose file on every push.

## API surface

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | per-dependency connectivity report |
| POST | `/ingest` | ingest one object: `{"object_name": "raw/adr-001.md"}` |
| POST | `/ingest/all` | ingest everything pending |
| GET | `/ingest/pending` | raw/ objects with no completed run (the DAG uses this) |
| POST | `/query` | `{"question": "...", "top_k": 5}` returns answer plus cited sources |
| GET | `/documents` | ingestion run history |
| GET | `/documents/{id}` | one run |
| DELETE | `/documents/{id}` | remove a run's chunks from both stores |

## When it misbehaves

```bash
make logs SERVICE=rag-api                 # any service name works
docker compose ps                         # who is unhealthy
curl http://localhost:8200/api/v1/heartbeat
docker compose exec -T postgres psql -U raguser -d ragdb -c "\dt"
```

The usual suspects: Airflow login fails because `airflow-init` has not
finished yet; queries time out because `ollama serve` is not running on the
host; answers are empty because nothing has been ingested (check
`/ingest/pending`).

## Layout

```
app/            the service: config, stores, chunking, embedding,
                ingestion, retrieval, generation, API
dags/           the Airflow pipeline
scripts/        seeder, GE validator, interactive query CLI
tests/          chunker unit tests
expectations/   Great Expectations suite
initdb/         carves out a separate airflow database in postgres
ollama/         host-side model puller
```

`exercises.md` has a set of guided experiments, from tracing a single
document through every store to replacing Chroma with pgvector. This is a
learning system; the best way to use it is to break it on purpose.

MIT licensed. PRs welcome, especially ones that delete code.
