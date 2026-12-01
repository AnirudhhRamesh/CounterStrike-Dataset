"""Discover S3 demos, queue processing jobs and start the configured worker pools."""

import gzip
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event

import yaml

from pipeline import CONFIG_FILES, STAGES
from dataset.release import finalize_dataset
from dataset.utils import sha256

from infra.aws.jobs import WORKER_STAGES, JobHeartbeat, Jobs, create_resources
from infra.aws.storage import S3Storage, ensure_release_bucket, publish_metadata
from infra.aws.utils import is_missing_s3_object, parse_s3_uri

DEFAULT_CONFIG = Path("configs/infra/aws.yaml")


def package_source(source, target):
    """Bundle runtime source files without Git history, scratch data or build outputs."""
    source = Path(source)
    files = [source / name for name in ("pyproject.toml", "uv.lock")]
    for name in ("src", "configs", "scripts", "tools/annotations", "tools/demoparser2"):
        files.extend(path for path in (source / name).rglob("*") if path.is_file() and not any(part in ("__pycache__", "bin", "obj") for part in path.relative_to(source).parts))
    if not all(path.is_file() for path in files[:2]) or not (source / "src/CounterStrike/infra").is_dir():
        raise ValueError("Launch from the project directory containing pyproject.toml, uv.lock and src/")
    with Path(target).open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
        with tarfile.open(mode="w", fileobj=compressed, dereference=True) as archive:
            for path in sorted(files):
                info = archive.gettarinfo(str(path), arcname=path.relative_to(source).as_posix())
                info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
                with path.open("rb") as stream:
                    archive.addfile(info, stream)
    return sha256(target)


def worker_task(config, run, run_uri, stage, pool, index):
    """Build a SkyPilot task that uses the run's queue region from any worker region."""
    folder = f"~/counterstrike-{run['name']}"
    setup = "\n".join([
        "set -eu", 'export PATH="$HOME/.local/bin:$PATH"', f"mkdir -p {folder}", f"tar -xzf /tmp/counterstrike-source.tar.gz -C {folder}", f"cd {folder}",
        "uv sync --frozen --no-dev --extra dataset --extra renderer --extra infra --extra masks" + (" --extra upload" if stage == "upload" else ""),
    ])
    if stage == "render":
        setup += "\n" + "\n".join([
            "sudo install -m 644 src/CounterStrike/renderer/docker/apparmor.profile /etc/apparmor.d/counterstrike-steam",
            "sudo apparmor_parser -r /etc/apparmor.d/counterstrike-steam",
            "sudo docker build -t counterstrike-nvenc -f src/CounterStrike/renderer/docker/Dockerfile .",
        ])
    if stage in ("postprocess", "annotate", "pack"):
        setup += "\nsudo apt-get update\nsudo apt-get install -y ffmpeg"
    if stage == "annotate":
        # Mesa draws masks on CPU-only machines without a display or GPU.
        setup += "\nsudo apt-get install -y libegl1 libegl-mesa0 libgl1-mesa-dri"

    command = ["uv", "run", "--no-sync", "python", "-m", "infra.aws.worker", "--stage", stage, "--run_uri", run_uri, "--region", config["region"]]
    if stage == "upload":
        command += ["--worker_index", str(index), "--worker_count", str(pool["count"])]
    resources = dict(cloud="aws", region=pool.get("region", config["region"]), **pool["resources"])
    return dict(resources=resources, num_nodes=1, file_mounts={"/tmp/counterstrike-source.tar.gz": run["source_uri"]}, setup=setup,
                run=f'set -eu\nexport PATH="$HOME/.local/bin:$PATH"\ncd {folder}\n' + shlex.join(command))


def start_workers(config, run, run_uri):
    """Start Python workers on EC2 through SkyPilot and arrange idle shutdown."""
    started = []
    launch_id = uuid.uuid4().hex[:6]
    try:
        with tempfile.TemporaryDirectory(prefix="cs2-launch-") as directory:
            # Start one worker per stage before expanding the larger pools.
            pools = {stage: config["workers"][stage] for stage in run["stages"]}
            for index in range(max((pool["count"] for pool in pools.values()), default=0)):
                for stage, pool in pools.items():
                    if index >= pool["count"]:
                        continue
                    name = f"{run['name']}-{stage}-{index}-{launch_id}"
                    task = worker_task(config, run, run_uri, stage, pool, index)
                    path = Path(directory) / f"{stage}-{index}.yaml"
                    path.write_text(yaml.safe_dump(task, sort_keys=False))
                    started.append(name)
                    subprocess.run(worker_launch_command(path, name), check=True)
        return started
    except BaseException:
        # Keep queued work, but remove machines started by an incomplete launch.
        if started:
            subprocess.run(["sky", "down", "--yes", *started], check=False)
        raise


def worker_launch_command(path, name):
    """Request a worker through SkyPilot and release it when its job exits."""
    return ["sky", "launch", str(path), "--cluster", name, "--yes", "--retry-until-up", "--detach-run", "--idle-minutes-to-autostop", "5", "--down"]


def stage_pools(config, stage):
    """Return the standard pool and any regional pools for the same stage."""
    return [config["workers"][stage], *config.get("regional_workers", {}).get(stage, [])]


def launch_worker_requests(commands, stopping):
    """Keep requesting workers for this pool until they are allocated or the batch ends."""
    for command in commands:
        if stopping.is_set():
            return
        with subprocess.Popen(command) as process:
            while process.poll() is None:
                if stopping.wait(2):
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    return
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)


@contextmanager
def request_workers(config, run, run_uri, matches):
    """Request each market independently while the release controller checks completed jobs."""
    launch_id = uuid.uuid4().hex[:6]
    stopping = Event()
    lanes, names = [], set()
    with tempfile.TemporaryDirectory(prefix="cs2-launch-") as directory:
        for stage in run["stages"]:
            pools = stage_pools(config, stage)
            commands = [[] for _ in pools]
            remaining = matches
            # Share the remaining slots across markets when a batch is smaller than the fleet.
            for index in range(max(pool["count"] for pool in pools)):
                for number, pool in enumerate(pools):
                    if index >= pool["count"] or not remaining:
                        continue
                    identifier = f"{stage}-{number}-{index}"
                    name = f"{run['name']}-{identifier}-{launch_id}"
                    names.add(name)
                    path = Path(directory) / f"{identifier}.yaml"
                    path.write_text(yaml.safe_dump(worker_task(config, run, run_uri, stage, pool, index), sort_keys=False))
                    commands[number].append(worker_launch_command(path, name))
                    remaining -= 1
                if not remaining:
                    break

            for pool_commands in commands:
                parallel = min(4, len(pool_commands))
                for lane in range(parallel):
                    lanes.append(pool_commands[lane::parallel])

        cancelling = False
        try:
            with ThreadPoolExecutor(max_workers=max(1, len(lanes))) as executor:
                requests = [executor.submit(launch_worker_requests, commands, stopping) for commands in lanes]
                try:
                    yield requests
                finally:
                    cancelling = any(not request.done() for request in requests)
                    stopping.set()
        finally:
            if cancelling:
                # The SkyPilot server can keep provisioning after a CLI process exits.
                active = subprocess.check_output(["sky", "api", "status", "--output", "json", "--limit", "none"])
                ids = [row["request_id"] for row in json.loads(active) if row.get("cluster_name") in names]
                if ids:
                    subprocess.run(["sky", "api", "cancel", "--yes", *ids], check=True)


def launch(demos, output, stage, pipeline_config, infra_config=DEFAULT_CONFIG, upload_config=Path("configs/infra/huggingface.yaml")):
    """Submit local pipeline stages against an S3 demos folder and output prefix."""
    import boto3

    config = yaml.safe_load(Path(infra_config).read_text())
    pipeline = yaml.safe_load(Path(pipeline_config).read_text())
    upload = yaml.safe_load(Path(upload_config).read_text())
    if stage == "upload" and not upload.get("repo_id"):
        raise ValueError("Set repo_id in the Hugging Face upload settings")
    bucket, prefix = parse_s3_uri(output)
    if not prefix.strip("/"):
        raise ValueError("Use a separate S3 prefix for this run")
    name = "cs2-" + re.sub(r"[^a-z0-9-]", "-", prefix.rstrip("/").split("/")[-1].lower())[:24] + "-" + hashlib.sha256(output.rstrip("/").encode()).hexdigest()[:8]
    if not 30 <= config["visibility_seconds"] <= 43200:
        raise ValueError("visibility_seconds must be between 30 and 43200")
    if stage not in (*WORKER_STAGES, "all", "finalize"):
        raise ValueError("Unknown pipeline stage")
    selected = (WORKER_STAGES if upload.get("repo_id") else STAGES) if stage == "all" else (stage,) if stage in WORKER_STAGES else ()
    for value in (config["workers"][name] for name in selected):
        if type(value["count"]) is not int or value["count"] < 0:
            raise ValueError("Worker counts must be nonnegative integers")
        if stage != "finalize" and value["count"] and not value["resources"].get("image_id"):
            raise ValueError("Configure each worker pool's prepared image_id before launching")

    if stage != "finalize" and any(config["workers"][name]["count"] for name in selected) and shutil.which("sky") is None:
        raise RuntimeError("Install SkyPilot with AWS support before launching workers, or set pool counts to zero to submit to an existing fleet")

    session = boto3.Session(region_name=config["region"])
    storage = S3Storage(output, session.client("s3"))
    run_uri = storage.uri("settings/run.json")
    if stage == "finalize":
        run = storage.read_json(run_uri)
        jobs = Jobs(session.client("sqs"), session.resource("dynamodb").Table(run["table"]), run["queues"], run["visibility_seconds"], run["retry_seconds"], run["max_attempts"])
        return dict(snapshot=finalize_remote(run, jobs, storage))

    if stage in ("preprocess", "all"):
        inputs = storage.list_demos(demos)
        if not inputs:
            raise ValueError("No .dem objects found under the S3 input prefix")
    elif stage == "upload":
        inputs = []
    else:
        previous_stage = STAGES[STAGES.index(stage) - 1]
        inputs = []
        previous_prefix = f"{storage.prefix}/jobs/{previous_stage}/"
        for page in storage.client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=previous_prefix):
            for item in page.get("Contents", []):
                if item["Key"].endswith("/result.json"):
                    uri = f"s3://{bucket}/{item['Key']}"
                    record = storage.read_json(uri)
                    if record["result"].get("total_clips", 1) and not record["result"].get("excluded"):
                        inputs.append(dict(record["job"], input_result=uri, job_id=record["result"]["demo_sha256"]))
        if not inputs:
            raise ValueError(f"No completed {previous_stage} results found in this run")

    with tempfile.TemporaryDirectory(prefix="cs2-settings-") as directory:
        archive = Path(directory) / "source.tar.gz"
        source_hash = package_source(Path.cwd(), archive)
        config_hashes = {key: sha256(pipeline[key]) for key in CONFIG_FILES}
        identity = dict(pipeline=pipeline, configs=config_hashes, source=source_hash)
        try:
            previous = storage.read_json(run_uri)
        except Exception as error:
            if not is_missing_s3_object(error):
                raise
            previous = None
        if previous is not None and previous.get("upload", {}).get("repo_id") and previous["upload"] != upload:
            raise ValueError("Use a separate upload run when changing the destination repository or revision")
        if previous is not None and previous["identity"] != identity:
            raise ValueError("Use a new S3 output prefix after changing code or processing settings")

        configs = {key: storage.upload_file(pipeline[key], f"settings/{key}.yaml") for key in CONFIG_FILES}
        source_uri = storage.upload_file(archive, f"settings/source-{source_hash}.tar.gz")
        release = config.get("release") or (previous or {}).get("release") or f"s3://{name}-release"
        release_bucket, release_prefix = parse_s3_uri(release)
        if release_bucket == bucket and (not release_prefix or prefix == release_prefix or prefix.startswith(release_prefix.rstrip("/") + "/")):
            raise ValueError("Use a release location that does not contain the private run files")
        if "pack" in selected:
            ensure_release_bucket(release, storage.client, config["region"])
        queues, table = create_resources(session.client("sqs"), session.resource("dynamodb"), name, config["visibility_seconds"], config["max_attempts"])
        run = dict(name=name, stages=list(selected), release=release, upload=upload, identity=identity, pipeline=pipeline, configs=configs, source_uri=source_uri, queues=queues, table=table,
                   visibility_seconds=config["visibility_seconds"], retry_seconds=config["retry_seconds"], max_attempts=config["max_attempts"], worker_idle_seconds=config["worker_idle_seconds"], worker_drain_seconds=config["worker_drain_seconds"])
        storage.write_json("settings/run.json", run)

    jobs = Jobs(session.client("sqs"), session.resource("dynamodb").Table(table), queues, run["visibility_seconds"], run["retry_seconds"], run["max_attempts"])
    for item in inputs:
        job = {key: item[key] for key in ("demo_uri", "source_id", "etag")}
        job.update(stage="preprocess" if stage == "all" else stage, job_id=item.get("job_id", item["source_id"]), chain=stage == "all")
        if "input_result" in item:
            job["input_result"] = item["input_result"]
        jobs.enqueue(job)
    workers = start_workers(config, run, run_uri)
    return dict(run_uri=run_uri, submitted=len(inputs), workers=workers)


def finalize_remote(run, jobs, storage):
    """Merge completed match metadata with one owner and publish a complete snapshot."""
    job = dict(stage="finalize", job_id="dataset")
    if not jobs.claim(job):
        raise RuntimeError("Another process is finalizing this dataset")
    heartbeat = JobHeartbeat(jobs, job)
    heartbeat.thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="cs2-finalize-") as directory:
            dataset = Path(directory)
            storage.download_match_metadata(dataset)
            paths = finalize_dataset(dataset / "match-results", dataset)
            if not paths:
                raise ValueError("No completed match metadata is available")
            snapshot = hashlib.sha256(''.join(sha256(path) for path in paths).encode()).hexdigest()
            for path in paths:
                heartbeat.check()
                storage.upload_file(path, f"snapshots/{snapshot}/{path.relative_to(dataset).as_posix()}")
            publish_metadata(storage, run["release"], dataset, paths)
            uri = storage.write_json("latest.json", dict(snapshot=f"snapshots/{snapshot}", dataset_root=run["release"]))
            jobs.complete(job, uri)
            return uri
    except Exception:
        jobs.failed(job, traceback.format_exc())
        raise
    finally:
        heartbeat.close()
