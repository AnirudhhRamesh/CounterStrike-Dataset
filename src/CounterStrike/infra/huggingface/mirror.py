"""Continuously mirror a release S3 prefix without reading processing jobs or matches."""

import hashlib
import json
import logging
import tempfile
import time
from pathlib import Path

from infra.aws.storage import S3Storage
from infra.aws.utils import is_missing_s3_object, parse_s3_uri
from infra.huggingface.upload import HuggingFaceUploader


def create_uploader(config, storage):
    """Read the worker's upload token without putting it in run settings or job messages."""
    token = None
    if config.get("token_secret"):
        import boto3
        client = boto3.client("secretsmanager", region_name=storage.client.meta.region_name)
        token = client.get_secret_value(SecretId=config["token_secret"])["SecretString"]
    return HuggingFaceUploader(config, token=token)


def is_metadata(path):
    """Keep indexes and release descriptions behind the files they describe."""
    return path.parts[0] in ("metadata", "indexes", "releases") or str(path) in ("README.md", "normalization_stats.json", "release.json")


class S3Mirror:
    """Copy changed objects in small groups and remember successful uploads in S3."""

    def __init__(self, source, config, state_storage, worker_index=0, worker_count=1, uploader=None):
        if not 0 <= worker_index < worker_count:
            raise ValueError("worker_index must be within worker_count")
        self.source = S3Storage(source, state_storage.client)
        self.storage = state_storage
        self.uploader = uploader if uploader is not None else create_uploader(config, state_storage)
        self.worker_index, self.worker_count = worker_index, worker_count
        self.buffer_bytes = int(config.get("buffer_gb", 20) * 1024 ** 3)
        if self.buffer_bytes <= 0:
            raise ValueError("buffer_gb must be positive")
        identity = f"{source.rstrip('/')}\n{config['repo_id']}\n{config.get('revision', 'main')}"
        key = hashlib.sha256(identity.encode()).hexdigest()[:20]
        self.state_prefix = f"mirrors/{key}/workers={worker_count}"
        self.completed = self._read_state(worker_index)

    def _read_state(self, index):
        """Load progress for this source, destination and worker assignment."""
        try:
            return self.storage.read_json(self.storage.uri(f"{self.state_prefix}/{index}.json"))
        except Exception as error:
            if not is_missing_s3_object(error):
                raise
            return {}

    def _save_state(self):
        """Record success only after Hugging Face has accepted the uploaded files."""
        self.storage.write_json(f"{self.state_prefix}/{self.worker_index}.json", self.completed)

    def _objects(self):
        """List source files and the versions visible at the start of this pass."""
        prefix = self.source.prefix + "/" if self.source.prefix else ""
        objects = {}
        for page in self.source.client.get_paginator("list_objects_v2").paginate(Bucket=self.source.bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                path = Path(item["Key"][len(prefix):])
                if item["Key"].endswith("/"):
                    continue
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("Release object path falls outside its prefix")
                objects[path.as_posix()] = dict(etag=item["ETag"], bytes=item["Size"])
        return objects

    def _upload(self, objects):
        """Download one group, upload it unchanged, then remove its temporary copies."""
        with tempfile.TemporaryDirectory(prefix="cs2-mirror-") as directory:
            root = Path(directory)
            for name, version in objects.items():
                self.source.download(self.source.uri(name), root / name, etag=version["etag"])
            self.uploader.upload_folder(root)
        self.completed.update(objects)
        self._save_state()

    def sync_once(self):
        """Copy changed data first; worker zero publishes metadata when every worker is caught up."""
        objects = self._objects()
        data = {name: version for name, version in objects.items() if not is_metadata(Path(name))}
        pending = {}
        size = uploaded = 0
        for name, version in sorted(data.items()):
            owner = int(hashlib.sha256(name.encode()).hexdigest(), 16) % self.worker_count
            if owner != self.worker_index or self.completed.get(name) == version:
                continue
            if pending and size + version["bytes"] > self.buffer_bytes:
                self._upload(pending)
                uploaded += len(pending)
                pending, size = {}, 0
            pending[name] = version
            size += version["bytes"]
        if pending:
            self._upload(pending)
            uploaded += len(pending)

        if self.worker_index != 0 or "release.json" not in objects:
            return dict(uploaded_files=uploaded, metadata_ready=False)
        completed = dict(self.completed)
        for index in range(1, self.worker_count):
            completed.update(self._read_state(index))
        if any(completed.get(name) != version for name, version in data.items()):
            return dict(uploaded_files=uploaded, metadata_ready=False)

        # The publisher writes release.json last. Wait if it is still replacing its metadata files.
        with tempfile.TemporaryDirectory(prefix="cs2-release-info-") as directory:
            path = self.source.download(self.source.uri("release.json"), Path(directory) / "release.json", etag=objects["release.json"]["etag"])
            details = json.loads(path.read_text())
        for item in details["files"]:
            bucket, key = parse_s3_uri(self.source.uri(item["path"]))
            info = self.source.client.head_object(Bucket=bucket, Key=key)
            if info.get("Metadata", {}).get("sha256") != item["sha256"]:
                return dict(uploaded_files=uploaded, metadata_ready=False)

        metadata = {name: version for name, version in objects.items() if is_metadata(Path(name))}
        if any(self.completed.get(name) != version for name, version in metadata.items()):
            self._upload(metadata)
            uploaded += len(metadata)
        return dict(uploaded_files=uploaded, metadata_ready=True)


def watch_release(run, storage, worker_index=0, worker_count=1):
    """Keep copying new or changed release files until this worker is stopped."""
    mirror = S3Mirror(run["release"], run["upload"], storage, worker_index, worker_count)
    while True:
        try:
            logging.info("Release mirror: %s", mirror.sync_once())
        except Exception:
            logging.exception("Release mirror failed; completed uploads are saved for retry")
        time.sleep(run["upload"].get("poll_seconds", 60))
