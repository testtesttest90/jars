# Exercises

Work through these after the stack runs end-to-end (`make up → seed → ingest → query`).

## Warm-up

1. **Trace a document.** Pick one seeded file. Find it in MinIO `raw/` and
   `processed/`, its run in `GET /documents`, its rows in `document_chunks`,
   and its vectors in Chroma. Write down the chain of IDs that connect them.
2. **Break a healthcheck.** Stop `chromadb` and watch `GET /health`. Why does
   the API stay up instead of crashing? Where is that decision made?
3. **Tune top_k.** Query the same question with `top_k` 1, 5, 20. How does
   answer quality change? When does more context hurt?

## Chunking

4. **Chunk-size experiment.** Re-ingest with `CHUNK_SIZE=128` and `=1024`
   (delete runs first via the API). Compare relevance scores for the same
   query. Explain the trade-off you observe.
5. **Overlap off.** Set `CHUNK_OVERLAP=0` and find a question whose answer
   spans a chunk boundary. Show that it degrades, then explain why overlap
   fixes it.

## Pipeline & orchestration

6. **Idempotency proof.** Trigger the DAG twice in a row. Show (queries,
   counts) that nothing is duplicated. Which two mechanisms guarantee this?
7. **Poison document.** Upload a corrupt PDF to `raw/` and trigger the DAG.
   What happens to the run record, the DAG state, and the other documents?
   Improve the behavior if you don't like it.
8. **Schedule it.** Change the DAG from manual to every 10 minutes. What new
   problem appears if seeding happens mid-run?

## Data quality

9. **Make validation fail.** Insert a bad row by hand
   (`chunk_text=''`, `object_name='bogus/x'`). Confirm both
   `make validate` and the DAG's validate task catch it.
10. **New expectation.** Add an expectation that `chroma_id` values are
    unique. Wire it into both the JSON suite and the DAG check.

## Extensions (pick one)

11. **Hybrid retrieval.** Add a keyword (ILIKE or full-text) search over
    `document_chunks` and merge results with the vector search.
12. **pgvector migration.** Replace ChromaDB with the pgvector extension.
    Keep the API contract identical; measure query latency before/after.
13. **Streaming answers.** Switch generation to Ollama's streaming mode and
    stream tokens through FastAPI with `StreamingResponse`.
