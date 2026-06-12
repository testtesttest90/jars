"""Thin wrapper around boto3 for our MinIO bucket layout.

Layout:
    raw/         incoming documents, not yet ingested
    processed/   copies of documents that finished ingestion
    embeddings/  JSON metadata produced during ingestion
"""

import json

import boto3
import structlog
from botocore.client import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

from .config import Settings

log = structlog.get_logger(__name__)

RAW_PREFIX = "raw/"
PROCESSED_PREFIX = "processed/"
EMBEDDINGS_PREFIX = "embeddings/"


class MinIOStore:
    def __init__(self, config: Settings) -> None:
        self.bucket = config.minio_bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=config.minio_endpoint,
            aws_access_key_id=config.minio_access_key,
            aws_secret_access_key=config.minio_secret_key,
            config=BotoConfig(signature_version="s3v4"),
            region_name="us-east-1",
        )
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            log.info("creating_bucket", bucket=self.bucket)
            self.client.create_bucket(Bucket=self.bucket)

    def ping(self) -> bool:
        try:
            self.client.head_bucket(Bucket=self.bucket)
            return True
        except (ClientError, BotoCoreError):
            return False

    def upload_document(self, local_path: str, object_name: str) -> str:
        if not object_name.startswith(RAW_PREFIX):
            object_name = RAW_PREFIX + object_name
        self.client.upload_file(local_path, self.bucket, object_name)
        uri = f"s3://{self.bucket}/{object_name}"
        log.info("uploaded_document", uri=uri)
        return uri

    def download_document(self, object_name: str) -> bytes:
        response = self.client.get_object(Bucket=self.bucket, Key=object_name)
        body = response["Body"].read()
        log.info("downloaded_document", object_name=object_name, size=len(body))
        return body

    def list_raw_documents(self) -> list[str]:
        keys: list[str] = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=RAW_PREFIX):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if not key.endswith("/.keep"):
                    keys.append(key)
        return keys

    def mark_processed(self, object_name: str) -> bool:
        target = object_name.replace(RAW_PREFIX, PROCESSED_PREFIX, 1)
        try:
            self.client.copy_object(
                Bucket=self.bucket,
                CopySource={"Bucket": self.bucket, "Key": object_name},
                Key=target,
            )
            log.info("marked_processed", source=object_name, target=target)
            return True
        except (ClientError, BotoCoreError) as exc:
            log.error("mark_processed_failed", object_name=object_name, error=str(exc))
            return False

    def upload_metadata(self, object_name: str, metadata: dict) -> bool:
        key = EMBEDDINGS_PREFIX + object_name.removeprefix(RAW_PREFIX) + ".json"
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=json.dumps(metadata, default=str).encode(),
                ContentType="application/json",
            )
            log.info("uploaded_metadata", key=key)
            return True
        except (ClientError, BotoCoreError) as exc:
            log.error("upload_metadata_failed", key=key, error=str(exc))
            return False

    def document_exists(self, object_name: str) -> bool:
        if not object_name.startswith(RAW_PREFIX):
            object_name = RAW_PREFIX + object_name
        try:
            self.client.head_object(Bucket=self.bucket, Key=object_name)
            return True
        except ClientError:
            return False
