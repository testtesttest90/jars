"""Airflow DAG: validate then ingest all pending raw/ documents via the rag-api.

The heavy lifting (embedding, chroma upserts) lives in the rag-api container;
this DAG drives it over HTTP so the Airflow image needs no ML dependencies.
"""

from datetime import datetime, timedelta

import requests
from airflow import DAG
from airflow.models import Variable
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook

DEFAULT_API_URL = "http://rag-api:8000"


def _api_url() -> str:
    return Variable.get("rag_api_url", default_var=DEFAULT_API_URL).rstrip("/")


def list_pending_documents(ti, **_):
    resp = requests.get(f"{_api_url()}/ingest/pending", timeout=30)
    resp.raise_for_status()
    pending = resp.json()["pending"]
    print(f"Pending documents: {len(pending)}")
    ti.xcom_push(key="pending_documents", value=pending)


def validate_documents(ti, **_):
    """Lightweight data-quality gate on already-ingested chunks.

    Mirrors the Great Expectations suite (scripts/validate_documents.py runs
    the full suite); failing rows here abort the DAG before new ingestion.
    """
    hook = PostgresHook(postgres_conn_id="rag_postgres")
    checks = {
        "null chunk_text": "SELECT count(*) FROM document_chunks WHERE chunk_text IS NULL",
        "chunk_text too short/long": (
            "SELECT count(*) FROM document_chunks "
            "WHERE length(chunk_text) < 10 OR length(chunk_text) > 2000"
        ),
        "bad object_name prefix": (
            "SELECT count(*) FROM document_chunks WHERE object_name !~ '^(raw|processed)/'"
        ),
        "chunk_index out of range": (
            "SELECT count(*) FROM document_chunks WHERE chunk_index < 0 OR chunk_index > 500"
        ),
    }
    failures = []
    for name, sql in checks.items():
        bad = hook.get_first(sql)[0]
        print(f"check '{name}': {bad} offending rows")
        if bad:
            failures.append(name)
    if failures:
        raise ValueError(f"Validation failed: {failures}")
    ti.xcom_push(key="validation", value="passed")


def ingest_documents(ti, **_):
    pending = ti.xcom_pull(task_ids="list_pending_documents", key="pending_documents") or []
    results = {"ingested": [], "failed": []}
    for object_name in pending:
        resp = requests.post(
            f"{_api_url()}/ingest", json={"object_name": object_name}, timeout=600
        )
        if resp.ok:
            body = resp.json()
            print(f"ingested {object_name}: {body['chunk_count']} chunks "
                  f"in {body['elapsed_ms']}ms")
            results["ingested"].append(object_name)
        else:
            print(f"FAILED {object_name}: {resp.status_code} {resp.text[:200]}")
            results["failed"].append(object_name)
    ti.xcom_push(key="ingest_results", value=results)
    if results["failed"]:
        raise ValueError(f"{len(results['failed'])} documents failed: {results['failed']}")


def log_summary(ti, **_):
    pending = ti.xcom_pull(task_ids="list_pending_documents", key="pending_documents") or []
    results = ti.xcom_pull(task_ids="ingest_documents", key="ingest_results") or {}
    hook = PostgresHook(postgres_conn_id="rag_postgres")
    total_chunks = hook.get_first("SELECT count(*) FROM document_chunks")[0]
    total_runs = hook.get_first(
        "SELECT count(*) FROM ingest_runs WHERE status='completed'"
    )[0]
    print("=== RAG ingestion summary ===")
    print(f"pending at start : {len(pending)}")
    print(f"ingested this run: {len(results.get('ingested', []))}")
    print(f"failed this run  : {len(results.get('failed', []))}")
    print(f"completed runs   : {total_runs}")
    print(f"total chunks     : {total_chunks}")


with DAG(
    dag_id="rag_ingestion_pipeline",
    description="Validate and ingest pending documents into the RAG knowledge base",
    start_date=datetime(2026, 1, 1),
    schedule=None,  # trigger manually or via `make ingest`
    catchup=False,
    default_args={
        "owner": "rag",
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
    },
    tags=["rag"],
) as dag:
    t_list = PythonOperator(
        task_id="list_pending_documents",
        python_callable=list_pending_documents,
    )
    t_validate = PythonOperator(
        task_id="validate_documents",
        python_callable=validate_documents,
    )
    t_ingest = PythonOperator(
        task_id="ingest_documents",
        python_callable=ingest_documents,
    )
    t_summary = PythonOperator(
        task_id="log_summary",
        python_callable=log_summary,
    )

    t_list >> t_validate >> t_ingest >> t_summary
