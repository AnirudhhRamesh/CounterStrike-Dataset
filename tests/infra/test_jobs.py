"""Check duplicate delivery, ownership, retries and stage handoffs."""

import pytest


def sample_job():
    return dict(stage="preprocess", job_id="source", source_id="source", demo_uri="s3://dataset-test/demos/a.dem", etag='"etag"', chain=True)


def test_duplicate_messages_only_allow_one_owner(aws):
    job = sample_job()
    aws.jobs.enqueue(job)
    aws.jobs.enqueue(job)
    first, second = aws.jobs.receive("preprocess"), aws.jobs.receive("preprocess")
    assert aws.jobs.claim(first)
    assert not aws.jobs.claim(second)
    aws.jobs.renew(first)
    aws.jobs.complete(first, "s3://dataset-test/result.json")
    assert not aws.jobs.claim(second)


def test_next_job_registration_is_idempotent(aws):
    job = sample_job()
    result = dict(demo_sha256="digest", total_clips=10)
    aws.jobs.enqueue_next(job, result, "s3://dataset-test/prepared.json")
    aws.jobs.enqueue_next(job, result, "s3://dataset-test/prepared.json")
    rows = aws.jobs.table.scan()["Items"]
    assert len(rows) == 1 and rows[0]["job_id"] == "render:digest"
    received = aws.jobs.receive("render")
    assert received["input_result"] == "s3://dataset-test/prepared.json"


def test_preprocessing_exclusions_do_not_queue_rendering(aws):
    aws.jobs.enqueue_next(sample_job(), dict(total_clips=0), "unused")
    assert aws.jobs.table.scan()["Count"] == 0


def test_stale_worker_cannot_complete_another_workers_job(aws):
    job = sample_job()
    aws.jobs.enqueue(job)
    first = aws.jobs.receive("preprocess")
    assert aws.jobs.claim(first)
    aws.jobs.table.update_item(Key=dict(job_id="preprocess:source"), UpdateExpression="SET lease_until=:zero", ExpressionAttributeValues={":zero": 0})
    second = dict(job)
    assert aws.jobs.claim(second)
    with pytest.raises(Exception):
        aws.jobs.complete(first, "wrong")
    aws.jobs.complete(second, "correct")


def test_failed_job_is_retried_then_retained_as_a_failure(aws):
    job = sample_job()
    aws.jobs.enqueue(job)
    received = aws.jobs.receive("preprocess")
    assert aws.jobs.claim(received)
    aws.jobs.failed(received, "first failure")
    assert aws.jobs.table.get_item(Key=dict(job_id="preprocess:source"))["Item"]["status"] == "retry"
    received = dict(job, receive_count=aws.jobs.max_attempts)
    assert aws.jobs.claim(received)
    aws.jobs.failed(received, "final failure")
    assert aws.jobs.table.get_item(Key=dict(job_id="preprocess:source"))["Item"]["status"] == "failed"
    assert aws.jobs.stages_finished("postprocess")


def test_downstream_workers_wait_for_upstream_jobs(aws):
    aws.jobs.enqueue(sample_job())
    assert not aws.jobs.stages_finished("render")
    assert not aws.jobs.stages_finished("postprocess")
