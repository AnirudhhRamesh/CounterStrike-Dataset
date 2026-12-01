"""Stage files locally and upload completed outputs to S3."""

import hashlib
import json
import logging
from pathlib import Path

import yaml

from pipeline import CONFIG_FILES
from dataset.utils import sha256

from infra.aws.utils import aws_error_code, is_missing_s3_object, parse_s3_uri


def ensure_release_bucket(uri, client, region):
    """Create the configured release bucket if it does not exist."""
    bucket, _ = parse_s3_uri(uri)
    try:
        client.head_bucket(Bucket=bucket)
    except Exception as error:
        code = aws_error_code(error)
        if code not in ("404", "NoSuchBucket", "NotFound"):
            raise
        options = {} if region == "us-east-1" else dict(CreateBucketConfiguration=dict(LocationConstraint=region))
        client.create_bucket(Bucket=bucket, **options)
        client.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration=dict(BlockPublicAcls=True, IgnorePublicAcls=True, BlockPublicPolicy=True, RestrictPublicBuckets=True))


def _is_match_file(path):
    """Recognize the public files produced when a match is packed."""
    if len(path.parts) != 4:
        return False
    folder = path.parts[0]
    return (
        (folder == "shards" and path.suffix == ".tar")
        or (folder == "labels" and path.suffix == ".parquet")
        or (folder == "annotations" and path.name == "visibility.parquet")
    )


class S3Storage:
    """Transfer one run's files while preserving completed uploads for retries."""

    def __init__(self, output, client=None):
        self.bucket, self.prefix = parse_s3_uri(output)
        self.prefix = self.prefix.rstrip("/")
        if client is None:
            import boto3
            client = boto3.client("s3")
        self.client = client

    def uri(self, relative):
        """Return the S3 location of a file within this run."""
        key = "/".join(part for part in (self.prefix, str(relative)) if part)
        return f"s3://{self.bucket}/{key}"

    def read_json(self, uri, *, missing_ok=False):
        """Read a JSON result or configuration from S3."""
        bucket, key = parse_s3_uri(uri)
        try:
            response = self.client.get_object(Bucket=bucket, Key=key)
        except Exception as error:
            if missing_ok and is_missing_s3_object(error):
                return None
            raise
        return json.loads(response["Body"].read())

    def write_json(self, relative, value):
        """Publish a complete JSON result after its files have been uploaded."""
        bucket, key = parse_s3_uri(self.uri(relative))
        self.client.put_object(Bucket=bucket, Key=key, Body=(json.dumps(value, indent=2) + "\n").encode())
        return self.uri(relative)

    def list_demos(self, prefix):
        """List demo objects and distinguish replacements at the same S3 path."""
        bucket, key = parse_s3_uri(prefix)
        key = key.rstrip("/") + "/" if key else ""
        demos = []
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=key):
            for item in page.get("Contents", []):
                if not item["Key"].endswith(".dem"):
                    continue
                uri = f"s3://{bucket}/{item['Key']}"
                identity = hashlib.sha256(f"{uri}\n{item['ETag']}".encode()).hexdigest()
                demos.append(dict(demo_uri=uri, source_id=identity, etag=item["ETag"]))
        return sorted(demos, key=lambda row: row["demo_uri"])

    def download(self, uri, path, etag=None):
        """Download to a temporary file and check it before exposing the local path."""
        bucket, key = parse_s3_uri(uri)
        info = self.client.head_object(Bucket=bucket, Key=key)
        if etag is not None and info.get("ETag") != etag:
            raise ValueError(f"Demo changed after it was queued: {uri}")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".download")
        try:
            self.client.download_file(bucket, key, str(temporary))
            checksum = info.get("Metadata", {}).get("sha256")
            if temporary.stat().st_size != info["ContentLength"] or (checksum and sha256(temporary) != checksum):
                raise ValueError(f"Downloaded file differs: {uri}")
            if etag is not None and self.client.head_object(Bucket=bucket, Key=key).get("ETag") != etag:
                raise ValueError(f"Demo changed while downloading: {uri}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def upload_file(self, path, relative):
        """Reuse an upload only when its stored size and checksum match."""
        path = Path(path)
        bucket, key = parse_s3_uri(self.uri(relative))
        checksum = sha256(path)
        try:
            previous = self.client.head_object(Bucket=bucket, Key=key)
        except Exception as error:
            if not is_missing_s3_object(error):
                raise
            previous = None
        if previous is None or previous["ContentLength"] != path.stat().st_size or previous.get("Metadata", {}).get("sha256") != checksum:
            self.client.upload_file(str(path), bucket, key, ExtraArgs={"Metadata": {"sha256": checksum}})
        stored = self.client.head_object(Bucket=bucket, Key=key)
        if stored["ContentLength"] != path.stat().st_size or stored.get("Metadata", {}).get("sha256") != checksum:
            raise ValueError(f"Uploaded file differs: {self.uri(relative)}")
        return self.uri(relative)

    def copy_file(self, source_uri, relative):
        """Copy an existing S3 file into the release without downloading it again."""
        source_bucket, source_key = parse_s3_uri(source_uri)
        source = self.client.head_object(Bucket=source_bucket, Key=source_key)
        bucket, key = parse_s3_uri(self.uri(relative))
        try:
            previous = self.client.head_object(Bucket=bucket, Key=key)
        except Exception as error:
            if not is_missing_s3_object(error):
                raise
            previous = None
        if previous is None or previous["ContentLength"] != source["ContentLength"] or previous.get("Metadata", {}).get("sha256") != source.get("Metadata", {}).get("sha256"):
            self.client.copy(dict(Bucket=source_bucket, Key=source_key), bucket, key, ExtraArgs=dict(CopySourceIfMatch=source["ETag"]))
        stored = self.client.head_object(Bucket=bucket, Key=key)
        if stored["ContentLength"] != source["ContentLength"] or stored.get("Metadata", {}).get("sha256") != source.get("Metadata", {}).get("sha256"):
            raise ValueError("Release copy differs from its source")
        return self.uri(relative)

    def write_config(self, name, settings):
        """Save worker settings as YAML so numeric thresholds keep their types."""
        uri = self.uri(f"settings/{name}.yaml")
        bucket, key = parse_s3_uri(uri)
        self.client.put_object(Bucket=bucket, Key=key, Body=yaml.safe_dump(settings, sort_keys=False).encode())
        return uri

    def download_config(self, run, directory):
        """Download processing settings and point them at local configuration files."""
        directory = Path(directory)
        config = dict(run["pipeline"])
        for name in CONFIG_FILES:
            config[name] = str(self.download(run["configs"][name], directory / f"{name}.yaml"))
        path = directory / "pipeline.yaml"
        path.write_text(yaml.safe_dump(config))
        return path

    def download_result(self, uri, root):
        """Restore the local files named by a completed stage result."""
        record = self.read_json(uri)
        root = Path(root).resolve()
        for item in record["files"]:
            path = (root / item["path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Stage result contains a path outside its workspace")
            self.download(item["uri"], path)
        return record["result"]

    def restore_partial_capture(self, job_id, root):
        """Reuse closed clips uploaded by an earlier rendering attempt."""
        bucket, prefix = parse_s3_uri(self.uri(f"jobs/render/{job_id}/files/"))
        root = Path(root).resolve()
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                path = (root / item["Key"].removeprefix(prefix)).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Capture path falls outside the workspace")
                self.download(f"s3://{bucket}/{item['Key']}", path)

    def upload_clip(self, root, clip_path, job_id):
        """Upload a closed clip, writing metadata last so retries see complete media."""
        root, clip_path = Path(root), Path(clip_path)
        paths = sorted((p for p in clip_path.rglob("*") if p.is_file()), key=lambda p: p.name == "metadata.json")
        for path in paths:
            self.upload_file(path, f"jobs/render/{job_id}/files/{path.relative_to(root).as_posix()}")

    def upload_result(self, root, job, result, release=None):
        """Upload stage outputs and then publish the file list consumed by the next worker."""
        if job["stage"] == "pack" and not release:
            raise ValueError("Configure a separate release S3 location before packing")

        root = Path(root)
        public_storage = S3Storage(release, self.client) if release else self
        files = []
        previous = self.read_json(job["input_result"])["files"] if job.get("input_result") else []
        previous_files = {item["path"]: item["uri"] for item in previous}
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.name.startswith(".") or path.name == "settings.json":
                continue
            relative = path.relative_to(root)
            if job["stage"] == "pack" and relative.parts[:2] == ("dataset", "clips"):
                continue
            public = job["stage"] == "pack" and relative.parts[:1] == ("dataset",) and _is_match_file(relative.relative_to("dataset"))
            target = relative.relative_to("dataset").as_posix() if public else f"jobs/{job['stage']}/{job['job_id']}/files/{relative.as_posix()}"
            # Reuse unchanged inputs instead of storing another copy at every stage.
            previous_uri = previous_files.get(relative.as_posix())
            if previous_uri and public:
                bucket, key = parse_s3_uri(previous_uri)
                previous_hash = self.client.head_object(Bucket=bucket, Key=key).get("Metadata", {}).get("sha256")
                if previous_hash == sha256(path):
                    files.append(dict(path=relative.as_posix(), uri=public_storage.copy_file(previous_uri, target)))
                    continue
            if previous_uri and not public:
                bucket, key = parse_s3_uri(previous_uri)
                previous_hash = self.client.head_object(Bucket=bucket, Key=key).get("Metadata", {}).get("sha256")
                if previous_hash == sha256(path):
                    files.append(dict(path=relative.as_posix(), uri=previous_uri))
                    continue
            files.append(dict(path=relative.as_posix(), uri=(public_storage if public else self).upload_file(path, target)))
        return self.write_json(f"jobs/{job['stage']}/{job['job_id']}/result.json", dict(result=result, files=files, job={key: value for key, value in job.items() if key not in ("receipt", "owner", "receive_count")}))

    def upload_reports(self, root, job_id, stage):
        """Keep detailed QA reports even when postprocessing fails later."""
        root = Path(root)
        try:
            for path in root.rglob("verification.json"):
                self.upload_file(path, f"jobs/{stage}/{job_id}/diagnostics/{path.relative_to(root).as_posix()}")
        except Exception:
            logging.exception("Could not upload the verification reports")

    def download_match_metadata(self, dataset, stage="pack"):
        """Fetch metadata only from stage results published after every shard was uploaded."""
        root = Path(dataset).resolve()
        bucket, prefix = parse_s3_uri(self.uri(f"jobs/{stage}/"))
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                if not item["Key"].endswith("/result.json"):
                    continue
                record = self.read_json(f"s3://{bucket}/{item['Key']}")
                for output in record["files"]:
                    relative = Path(output["path"])
                    if relative.parts[:2] != ("dataset", "match-results"):
                        continue
                    path = (root / relative.relative_to("dataset")).resolve()
                    if not path.is_relative_to(root):
                        raise ValueError("Metadata path falls outside the dataset")
                    self.download(output["uri"], path)


def publish_metadata(storage, release_uri, dataset, paths):
    """Publish metadata after its data files, then mark the complete metadata set."""
    release = S3Storage(release_uri, storage.client)
    files = []
    for path in paths:
        relative = path.relative_to(dataset).as_posix()
        release.upload_file(path, relative)
        files.append(dict(path=relative, sha256=sha256(path)))
    return release.write_json("release.json", dict(files=files))
