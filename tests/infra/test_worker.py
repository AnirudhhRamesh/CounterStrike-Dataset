"""Exercise the full queue/file handoff using the same pipeline interface on each worker."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from dataset.release import save_match_metadata
from pipeline import CONFIG_FILES, STAGES
from dataset.utils import write_json
from dataset.utils import get_match_path
from infra.aws.launcher import finalize_remote
from infra.aws.worker import process_job


@pytest.fixture
def workload(aws, tmp_path):
    configs = {}
    for name in CONFIG_FILES:
        path = tmp_path / f"{name}.yaml"
        path.write_text('{}\n')
        configs[name] = aws.storage.upload_file(path, f"settings/{name}.yaml")
    aws.s3.put_object(Bucket="dataset-test", Key="demos/a.dem", Body=b"demo contents")
    source = aws.storage.list_demos("s3://dataset-test/demos/")[0]
    job = dict(source, stage="preprocess", job_id=source["source_id"], chain=True)
    run = dict(configs=configs, pipeline=dict(generate_boxes=False), release="s3://dataset-test/release")
    calls = []

    class Pipeline:
        def __init__(self, output, config):
            self.work = Path(output) / "work"
            self.work_dataset = self.work / "dataset"

        def preprocess_demo(self, demo):
            calls.append("preprocess")
            digest = hashlib.sha256(demo.read_bytes()).hexdigest()
            row = dict(demo_sha256=digest, match_id=digest[:10], map="de_dust2", total_clips=1, demo_path=str(demo))
            match = self.work_dataset / "clips" / get_match_path(row["map"], row["match_id"])
            write_json(match / "preprocess.json", row)
            return row

        def render_match(self, demo, match, on_complete=None):
            calls.append("render")
            assert demo.read_bytes() == b"demo contents"
            row = json.loads((match / "preprocess.json").read_text())
            clip = match / "round=000/pov=00"
            clip.mkdir(parents=True, exist_ok=True)
            for name in ("rgb.mp4", "audio.flac", "metadata.json"):
                (clip / name).write_bytes(name.encode())
            if on_complete:
                on_complete([(clip, dict(frames=2))])
            result = dict(row, row=row, render_config={})
            write_json(match / "capture.json", result)
            return result

        def postprocess_match(self, match):
            calls.append("postprocess")
            assert (match / "round=000/pov=00/rgb.mp4").read_bytes() == b"rgb.mp4"
            row = json.loads((match / "capture.json").read_text())["row"]
            for name, values in [('matches', dict(match_id=row['match_id'], map=row['map'])), ('rounds', dict(match_id=row['match_id'], round_id=0)), ('clips', dict(match_id=row['match_id'], round_id=0, pov_id=0))]:
                path = self.work_dataset / "metadata" / f"{name}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([values]).to_parquet(path, index=False)
            result = dict(row, included_clips=1)
            write_json(match / "postprocess.json", result)
            return result

        def annotate_match(self, match):
            calls.append("annotate")
            assert (match / "postprocess.json").exists()
            row = json.loads((match / "capture.json").read_text())["row"]
            write_json(match / "annotations.json", dict(row, timings={}))
            return row

        def pack_match(self, match, output):
            calls.append("pack")
            assert output == self.work_dataset
            assert (match / "annotations.json").exists()
            row = json.loads((match / "capture.json").read_text())["row"]
            relative = get_match_path(row["map"], row["match_id"])
            shard = output / "shards" / relative / "000000.tar"
            shard.parent.mkdir(parents=True, exist_ok=True)
            shard.write_bytes(b"packed")
            index = output / "indexes/shards.parquet"
            index.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([dict(match_id=row["match_id"], file=shard.relative_to(output).as_posix())]).to_parquet(index, index=False)
            save_match_metadata(self.work_dataset, row["map"], row["match_id"], index)
            return dict(row, included_clips=1)

    return run, job, Pipeline, calls


def test_stages_transfer_inputs_queue_successors_and_finalize(aws, workload):
    run, job, factory, calls = workload
    aws.jobs.enqueue(job)
    for stage in STAGES:
        received = aws.jobs.receive(stage)
        assert process_job(received, run, aws.jobs, aws.storage, factory)
        item = aws.jobs.table.get_item(Key=dict(job_id=f"{stage}:{received['job_id']}"))["Item"]
        assert item['status'] == 'complete'
    assert calls == list(STAGES)
    uri = finalize_remote(run, aws.jobs, aws.storage)
    pointer = aws.storage.read_json(uri)
    assert pointer['snapshot'].startswith('snapshots/')
    assert finalize_remote(run, aws.jobs, aws.storage) == uri
    index = aws.s3.get_object(Bucket='dataset-test', Key=f"run/{pointer['snapshot']}/indexes/shards.parquet")['Body'].read()
    import io
    entry = pd.read_parquet(io.BytesIO(index)).iloc[0]
    assert aws.s3.get_object(Bucket='dataset-test', Key='release/'+entry.file)['Body'].read() == b'packed'


def test_failure_after_upload_reuses_completed_preprocessing(aws, workload, monkeypatch):
    run, job, factory, calls = workload
    aws.jobs.enqueue(job)
    received = aws.jobs.receive('preprocess')
    original = aws.jobs.enqueue_next
    monkeypatch.setattr(aws.jobs, 'enqueue_next', lambda *args: (_ for _ in ()).throw(OSError('queue interrupted')))
    with pytest.raises(OSError, match='queue interrupted'):
        process_job(received, run, aws.jobs, aws.storage, factory)
    assert aws.storage.read_json(aws.storage.uri(f"jobs/preprocess/{received['job_id']}/result.json"))['result']['total_clips'] == 1
    monkeypatch.setattr(aws.jobs, 'enqueue_next', original)
    retried = aws.jobs.receive('preprocess')
    assert process_job(retried, run, aws.jobs, aws.storage, factory)
    assert aws.jobs.receive('render')['input_result'].endswith('/result.json')
    assert calls == ['preprocess']  # The ready result is reused after only the queue handoff failed.


def test_pipeline_error_is_recorded_and_does_not_queue_next_stage(aws, workload):
    run, job, factory, calls = workload
    class Failing(factory):
        def preprocess_demo(self, path):
            raise RuntimeError('parser failed')
    aws.jobs.enqueue(job)
    received = aws.jobs.receive('preprocess')
    with pytest.raises(RuntimeError, match='parser failed'):
        process_job(received, run, aws.jobs, aws.storage, Failing)
    row = aws.jobs.table.get_item(Key=dict(job_id=f"preprocess:{job['job_id']}"))["Item"]
    assert row['status'] == 'retry'
    assert 'Traceback' in row['error'] and 'parser failed' in row['error']
    assert aws.jobs.table.scan()['Count'] == 1


@pytest.mark.parametrize("planned_clips", [["r000_p00"], ["r001_p00"]])
def test_release_preprocessing_checks_clip_ids_before_rendering(aws, workload, planned_clips):
    run, job, factory, calls = workload
    job.update(job_id=hashlib.sha256(b"demo contents").hexdigest(), clip_ids=planned_clips, total_clips=len(planned_clips))

    class Planned(factory):
        def preprocess_demo(self, path):
            return dict(super().preprocess_demo(path), clip_ids=["r000_p00"])

    aws.jobs.enqueue(job)
    received = aws.jobs.receive("preprocess")
    if planned_clips == ["r000_p00"]:
        assert process_job(received, run, aws.jobs, aws.storage, Planned)
        render = aws.jobs.receive("render")
        assert render["job_id"] == job["job_id"]
        assert render["input_result"] == aws.storage.uri(f"jobs/preprocess/{job['job_id']}/result.json")
    else:
        with pytest.raises(ValueError, match="differs from the release plan"):
            process_job(received, run, aws.jobs, aws.storage, Planned)
        assert aws.jobs.table.scan()["Count"] == 1
    assert calls == ["preprocess"]


def test_finalization_failure_preserves_the_previous_pointer(aws, workload, monkeypatch):
    run, job, factory, calls = workload
    aws.jobs.enqueue(job)
    for stage in STAGES:
        assert process_job(aws.jobs.receive(stage), run, aws.jobs, aws.storage, factory)
    finalize_remote(run, aws.jobs, aws.storage)
    before = aws.storage.read_json(aws.storage.uri('latest.json'))
    monkeypatch.setattr(aws.storage, 'upload_file', lambda *args: (_ for _ in ()).throw(OSError('interrupted')))
    with pytest.raises(OSError, match='interrupted'):
        finalize_remote(run, aws.jobs, aws.storage)
    assert aws.storage.read_json(aws.storage.uri('latest.json')) == before


def test_failed_clip_upload_does_not_queue_postprocessing_and_can_resume(aws, workload, monkeypatch):
    run, job, factory, calls = workload
    aws.jobs.enqueue(job)
    assert process_job(aws.jobs.receive('preprocess'), run, aws.jobs, aws.storage, factory)
    received = aws.jobs.receive('render')
    original = aws.storage.upload_clip
    monkeypatch.setattr(aws.storage, 'upload_clip', lambda *args: (_ for _ in ()).throw(OSError('clip upload failed')))
    with pytest.raises(OSError, match='clip upload failed'):
        process_job(received, run, aws.jobs, aws.storage, factory)
    assert all(item['stage'] != 'postprocess' for item in aws.jobs.table.scan()['Items'])
    monkeypatch.setattr(aws.storage, 'upload_clip', original)
    assert process_job(aws.jobs.receive('render'), run, aws.jobs, aws.storage, factory)
    assert aws.jobs.receive('postprocess')['stage'] == 'postprocess'


def test_render_retry_counts_restored_clips_once(aws, workload, monkeypatch):
    run, job, factory, _ = workload
    aws.jobs.enqueue(job)
    assert process_job(aws.jobs.receive("preprocess"), run, aws.jobs, aws.storage, factory)

    with monkeypatch.context() as patch:
        def fail_result_upload(*args, **kwargs):
            raise OSError("result upload interrupted")

        patch.setattr(aws.storage, "upload_result", fail_result_upload)
        with pytest.raises(OSError, match="result upload interrupted"):
            process_job(aws.jobs.receive("render"), run, aws.jobs, aws.storage, factory)

    upload_clip = Mock(wraps=aws.storage.upload_clip)
    monkeypatch.setattr(aws.storage, "upload_clip", upload_clip)
    received = aws.jobs.receive("render")
    assert process_job(received, run, aws.jobs, aws.storage, factory)
    upload_clip.assert_not_called()
    record = aws.jobs.table.get_item(Key=dict(job_id=f"render:{received['job_id']}"))["Item"]
    assert record["uploaded_clips"] == 1


def test_worker_renews_long_jobs_and_stops_renewing_after_completion(aws):
    import time
    from infra.aws.jobs import JobHeartbeat

    aws.jobs.visibility_seconds = 3
    job = dict(stage="preprocess", job_id="heartbeat")
    aws.jobs.enqueue(job)
    received = aws.jobs.receive('preprocess')
    assert aws.jobs.claim(received)
    heartbeat = JobHeartbeat(aws.jobs, received)
    heartbeat.thread.start()
    try:
        time.sleep(1.1)
        heartbeat.check()
        item = aws.jobs.table.get_item(Key=dict(job_id='preprocess:heartbeat'))['Item']
        assert item['lease_until'] > item['started_at'] + 3
    finally:
        heartbeat.close()
    assert not heartbeat.thread.is_alive()


def test_aws_upload_token_is_read_from_secret_without_entering_settings(aws, monkeypatch):
    import boto3
    from infra.huggingface import mirror
    client = boto3.client('secretsmanager', region_name='us-east-1')
    client.create_secret(Name='dataset-upload-token', SecretString='test-hf-token')
    received = {}
    def uploader(config, token=None):
        received.update(config=config, token=token)
        return object()
    monkeypatch.setattr(mirror, 'HuggingFaceUploader', uploader)
    config = dict(repo_id='test/dataset', token_secret='dataset-upload-token')
    mirror.create_uploader(config, aws.storage)
    assert received['token'] == 'test-hf-token'
    assert 'test-hf-token' not in str(config)
