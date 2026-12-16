"""Download queued inputs, run a local pipeline stage and upload its outputs."""

import argparse
import json
import logging
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dataset.utils import get_match_path, write_json

from infra.aws.jobs import WORKER_STAGES, JobHeartbeat, Jobs
from infra.aws.storage import S3Storage
from pipeline import DatasetPipeline


def main():
    """Start a worker for the run and stage named by its launch command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=WORKER_STAGES, required=True)
    parser.add_argument("--run_uri", required=True, help="S3 URI of the uploaded run settings")
    parser.add_argument("--region", required=True)
    parser.add_argument("--worker_index", type=int, default=0)
    parser.add_argument("--worker_count", type=int, default=1)

    args = parser.parse_args()

    import boto3
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    session = boto3.Session(region_name=args.region)
    storage = S3Storage(args.run_uri.rsplit("/settings/", 1)[0], session.client("s3"))
    run = storage.read_json(args.run_uri)
    if args.stage == "upload":
        from infra.huggingface.mirror import watch_release
        watch_release(run, storage, args.worker_index, args.worker_count)
        return

    jobs = Jobs(session.client("sqs"), session.resource("dynamodb").Table(run["table"]), run["queues"], run["visibility_seconds"], run["retry_seconds"], run["max_attempts"])
    run_worker(args.stage, run, jobs, storage)


def run_worker(stage, run, jobs, storage):
    """Take jobs from this stage's queue until the worker can shut down."""
    idle_since = time.monotonic()
    while True:
        job = jobs.receive(stage)
        if job is not None:
            idle_since = time.monotonic()
            try:
                process_job(job, run, jobs, storage)
            except Exception:
                logging.exception("Stage failed; its queue message remains available for retry")
            continue

        # An empty render queue may still be waiting for preprocessing to finish.
        if jobs.queues_busy(stage):
            idle_since = time.monotonic()
            continue

        idle = time.monotonic() - idle_since
        if idle >= run["worker_drain_seconds"] and jobs.stages_finished(stage):
            return

        if idle > run["worker_idle_seconds"]:
            logging.info("Worker idle limit reached. A later launch can resume the run.")
            return


def process_job(job, run, jobs, storage, pipeline_factory=DatasetPipeline):
    """Claim a job, save its result and queue the next stage."""
    if not jobs.claim(job):
        return False

    directory = None
    heartbeat = JobHeartbeat(jobs, job)
    heartbeat.thread.start()
    try:
        result_uri = storage.uri(f"jobs/{job['stage']}/{job['job_id']}/result.json")
        previous = storage.read_json(result_uri, missing_ok=True)
        if previous is None:
            directory = tempfile.TemporaryDirectory(prefix=f"cs2-{job['stage']}-")
            workspace = Path(directory.name)
            result = run_stage(job, run, jobs, storage, workspace, heartbeat, pipeline_factory)
            heartbeat.check()
            result_uri = storage.upload_result(workspace / "work", job, result, release=run.get("release"))
        else:
            result = previous["result"]

        # Queue the next stage first so a retry can finish handing off the saved result.
        heartbeat.check()
        jobs.enqueue_next(job, result, result_uri)
        jobs.complete(job, result_uri)
        jobs.delete_message(job)
        return True
    except Exception:
        if directory is not None:
            storage.upload_reports(Path(directory.name) / "work", job["job_id"], job["stage"])
        jobs.failed(job, traceback.format_exc())
        raise
    finally:
        heartbeat.close()
        if directory is not None:
            directory.cleanup()


def run_stage(job, run, jobs, storage, workspace, heartbeat, pipeline_factory):
    """Set up the local files and run the stage named in the job."""
    stage = job["stage"]
    config = storage.download_config(run, workspace / "config")
    pipeline = pipeline_factory(workspace, config)
    work = pipeline.work
    work_dataset = work / "dataset"
    demo = workspace / "inputs" / (Path(job["demo_uri"]).name if stage == "preprocess" else "demo.dem")

    # Box annotations read camera offsets from the original demo.
    if stage in ("preprocess", "render") or (stage == "annotate" and run["pipeline"].get("generate_boxes", True)):
        storage.download(job["demo_uri"], demo, etag=job["etag"])

    if stage == "preprocess":
        result = pipeline.preprocess_demo(demo)
        if "clip_ids" in job and (result["demo_sha256"] != job["job_id"] or result.get("excluded")
                                  or result["total_clips"] != job["total_clips"] or set(result["clip_ids"]) != set(job["clip_ids"])):
            raise ValueError(f"Preprocessed demo or clip selection differs from the release plan: {job['job_id']}")
        return result

    previous = storage.download_result(job["input_result"], work)
    match = work_dataset / "clips" / get_match_path(previous["map"], previous["match_id"])
    if stage == "render":
        storage.restore_partial_capture(job["job_id"], work)
        return render_and_upload(pipeline, demo, match, work, job, jobs, storage, heartbeat)

    capture = json.loads((match / "capture.json").read_text())
    capture["row"].update(demo_path=str(demo), prepared_path=str(match))
    write_json(match / "capture.json", capture)

    if stage == "pack":
        return pipeline.pack_match(match, work_dataset)

    operations = {
        "postprocess": pipeline.postprocess_match,
        "annotate": pipeline.annotate_match,
    }
    return operations[stage](match)


def render_and_upload(pipeline, demo, match, work, job, jobs, storage, heartbeat):
    """Render missing clips and upload each one as it finishes."""
    uploaded_clips = {path.parent for path in match.glob("round=*/pov=*/metadata.json")}
    jobs.progress(job, len(uploaded_clips))

    def upload_completed(completed):
        for clip_path, _ in completed:
            if clip_path in uploaded_clips:
                continue

            heartbeat.check()
            storage.upload_clip(work, clip_path, job["job_id"])
            uploaded_clips.add(clip_path)
            jobs.progress(job, len(uploaded_clips))

    futures = []
    with ThreadPoolExecutor(max_workers=1) as uploader:
        def queue_uploads(completed):
            for future in futures:
                if future.done():
                    future.result()
            futures.append(uploader.submit(upload_completed, completed))

        result = pipeline.render_match(demo, match, on_complete=queue_uploads)
        for future in futures:
            future.result()
    return result


if __name__ == "__main__":
    main()
