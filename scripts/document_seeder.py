"""Generate synthetic documents and upload them to MinIO raw/.

Three categories: incident reports, data quality reports, ADRs.

Usage:
    python scripts/document_seeder.py --count 10        # 10 per category (30 total)
    python scripts/document_seeder.py --count 5 --dry-run
"""

import argparse
import os
import random
import sys
import tempfile

import boto3
from botocore.client import Config as BotoConfig
from dotenv import load_dotenv

load_dotenv()

PIPELINES = ["orders-etl", "clickstream-stream", "billing-batch", "crm-sync",
             "warehouse-loader", "ml-feature-pipeline"]
SEVERITIES = ["SEV-1", "SEV-2", "SEV-3", "SEV-4"]
ROOT_CAUSES = [
    "schema drift in upstream source table",
    "expired service-account credentials",
    "out-of-memory in the Spark executor",
    "Kafka consumer lag exceeded retention window",
    "duplicate primary keys after a backfill",
    "network partition between the scheduler and workers",
    "misconfigured timezone in partition logic",
]
DATASETS = ["orders", "customers", "payments", "events", "inventory", "shipments"]
EXPECTATION_TYPES = [
    "expect_column_values_to_not_be_null",
    "expect_column_values_to_be_unique",
    "expect_column_values_to_be_between",
    "expect_table_row_count_to_be_between",
]
ADR_TOPICS = [
    ("Use ChromaDB for vector search", "We need semantic retrieval over document chunks."),
    ("Adopt MinIO as the object store", "Documents must be stored S3-compatibly on-prem."),
    ("Orchestrate ingestion with Airflow", "Batch ingestion needs retries and observability."),
    ("Chunk on sentence boundaries", "Character-only chunking splits sentences mid-thought."),
    ("Run LLM inference locally with Ollama", "No document content may leave the network."),
    ("Store chunk metadata in PostgreSQL", "We need auditable lineage for every chunk."),
    ("Use all-MiniLM-L6-v2 embeddings", "384-dim model balances quality and CPU speed."),
    ("Validate chunks with Great Expectations", "Bad chunks silently poison retrieval."),
    ("Expose the platform via FastAPI", "Consumers need a typed, documented REST surface."),
    ("Keep ingestion idempotent", "Re-running the DAG must not duplicate vectors."),
]


def incident_report(i: int) -> tuple[str, str]:
    pipeline = random.choice(PIPELINES)
    severity = random.choice(SEVERITIES)
    cause = random.choice(ROOT_CAUSES)
    mttr = random.randint(12, 480)
    body = f"""INCIDENT REPORT
incident_id: INC-{2026000 + i}
severity: {severity}
pipeline: {pipeline}
mttr_minutes: {mttr}

Summary:
On-call was paged after the {pipeline} pipeline began failing. Downstream
consumers observed stale data for approximately {mttr} minutes before
service was restored.

Root cause:
The investigation identified {cause}. The failure surfaced first as task
retries in the orchestrator and then as alert noise from freshness checks.

Resolution:
The team rolled back the offending change, replayed the affected partitions,
and verified row counts against the source system. Data quality checks were
re-run and passed.

Follow-ups:
- Add a pre-deploy schema compatibility check for {pipeline}.
- Tighten alert thresholds so detection happens before consumer impact.
- Document the replay runbook used during this incident.
"""
    return f"incident-{i:03d}.txt", body


def dq_report(i: int) -> tuple[str, str]:
    pipeline = random.choice(PIPELINES)
    dataset = random.choice(DATASETS)
    total = random.randint(50_000, 5_000_000)
    failures = random.randint(0, 2_000)
    expectation = random.choice(EXPECTATION_TYPES)
    status = "PASSED" if failures == 0 else "FAILED"
    body = f"""DATA QUALITY REPORT
pipeline: {pipeline}
dataset: {dataset}
total_rows: {total}
failures: {failures}
expectation_type: {expectation}
status: {status}

Details:
The nightly validation run for the {dataset} dataset produced by the
{pipeline} pipeline evaluated {total} rows. The expectation {expectation}
recorded {failures} failing rows.

Assessment:
{"All expectations passed; no action required." if failures == 0 else
 "Failures exceed the zero-tolerance policy for this dataset. The owning "
 "team was notified and the partition was quarantined pending a backfill."}

Notes:
Validation history is retained for 90 days and trended on the data quality
dashboard. Repeated failures of the same expectation trigger an incident.
"""
    return f"dq-report-{i:03d}.txt", body


def adr(i: int) -> tuple[str, str]:
    title, context = ADR_TOPICS[i % len(ADR_TOPICS)]
    body = f"""# ADR-{i:03d}: {title}

## Status
Accepted

## Context
{context} The team evaluated several alternatives, weighing operational
complexity, learning value, and how well each option fits a local-first
deployment with no external API dependencies.

## Decision
We will {title.lower()}. The decision applies to the RAG knowledge platform
and any future internal services built on the same stack.

## Consequences
- Positive: simpler local development and reproducible environments.
- Positive: the team builds operational experience with the chosen tool.
- Negative: we own upgrades, backups, and capacity planning ourselves.
- Risk: revisit this decision if document volume grows past one million.
"""
    return f"adr-{i:03d}.md", body


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed synthetic documents into MinIO raw/")
    parser.add_argument("--count", type=int, default=10, help="documents per category")
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    parser.add_argument("--dry-run", action="store_true", help="print, don't upload")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    endpoint = os.getenv("MINIO_ENDPOINT", "http://localhost:9100")
    bucket = os.getenv("MINIO_BUCKET", "rag-documents")
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=os.getenv("MINIO_ROOT_USER", "minioadmin"),
        aws_secret_access_key=os.getenv("MINIO_ROOT_PASSWORD", "minioadmin"),
        config=BotoConfig(signature_version="s3v4"),
        region_name="us-east-1",
    )

    generators = [incident_report, dq_report, adr]
    uploaded = 0
    for gen in generators:
        for i in range(1, args.count + 1):
            name, body = gen(i)
            key = f"raw/{name}"
            if args.dry_run:
                print(f"--- {key} ---\n{body[:200]}...\n")
                continue
            with tempfile.NamedTemporaryFile("w", suffix=name, delete=False) as f:
                f.write(body)
                path = f.name
            s3.upload_file(path, bucket, key)
            os.unlink(path)
            uploaded += 1
            print(f"uploaded s3://{bucket}/{key}")

    print(f"\nDone: {uploaded} documents uploaded to {endpoint}/{bucket}/raw/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
