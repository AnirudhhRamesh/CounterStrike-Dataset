"""Queue dataset stages and record which worker owns each job."""

import json
import socket
import threading
import time
import uuid

from pipeline import STAGES

from infra.aws.utils import aws_error_code

WORKER_STAGES = (*STAGES, "upload")


def create_resources(sqs, dynamodb, name, visibility_seconds=900, max_attempts=5):
    """Create stage queues, failed-message queues and one progress table."""
    queues = {}
    for stage in STAGES:
        failed = sqs.create_queue(QueueName=f"{name}-{stage}-failed", Attributes={"MessageRetentionPeriod": "1209600"})["QueueUrl"]
        arn = sqs.get_queue_attributes(QueueUrl=failed, AttributeNames=["QueueArn"])["Attributes"]["QueueArn"]
        queues[stage] = sqs.create_queue(QueueName=f"{name}-{stage}", Attributes={
            "VisibilityTimeout": str(visibility_seconds), "MessageRetentionPeriod": "1209600",
            "RedrivePolicy": json.dumps(dict(deadLetterTargetArn=arn, maxReceiveCount=max_attempts)),
        })["QueueUrl"]
    table = dynamodb.Table(f"{name}-jobs")
    try:
        table.load()
    except dynamodb.meta.client.exceptions.ResourceNotFoundException:
        table = dynamodb.create_table(TableName=f"{name}-jobs", KeySchema=[dict(AttributeName="job_id", KeyType="HASH")],
                                      AttributeDefinitions=[dict(AttributeName="job_id", AttributeType="S")], BillingMode="PAY_PER_REQUEST")
        table.wait_until_exists()
    return queues, table.name


def conditional_failure(error):
    """Recognize a job already registered or owned by another worker."""
    return aws_error_code(error) == "ConditionalCheckFailedException"


class Jobs:
    """Claim jobs, renew long-running work and queue completed stages' successors."""

    def __init__(self, sqs, table, queues, visibility_seconds=900, retry_seconds=30, max_attempts=5):
        self.sqs, self.table, self.queues = sqs, table, queues
        self.visibility_seconds, self.retry_seconds = visibility_seconds, retry_seconds
        self.max_attempts = max_attempts

    def enqueue(self, job):
        """Remember a job before sending its queue message."""
        key = f"{job['stage']}:{job['job_id']}"
        try:
            self.table.put_item(Item=dict(job_id=key, stage=job["stage"], status="pending", queued_at=int(time.time()), total_clips=job.get("total_clips", 0), payload=json.dumps(job)), ConditionExpression="attribute_not_exists(job_id)")
        except Exception as error:
            if not conditional_failure(error):
                raise
            previous = self.table.get_item(Key=dict(job_id=key), ConsistentRead=True)["Item"]
            if previous["status"] == "complete":
                return
        # Sending again after an interrupted submission is safe: only one worker can claim the job.
        self.sqs.send_message(QueueUrl=self.queues[job["stage"]], MessageBody=json.dumps(job))

    def receive(self, stage):
        """Wait for one stage job, returning None when the queue is empty."""
        response = self.sqs.receive_message(QueueUrl=self.queues[stage], MaxNumberOfMessages=1, WaitTimeSeconds=20, VisibilityTimeout=self.visibility_seconds, MessageSystemAttributeNames=["ApproximateReceiveCount"])
        messages = response.get("Messages", [])
        if not messages:
            return None
        job = json.loads(messages[0]["Body"])
        if job["stage"] != stage:
            raise ValueError("Queue message names a different stage")
        job["receipt"] = messages[0]["ReceiptHandle"]
        job["receive_count"] = int(messages[0].get("Attributes", {}).get("ApproximateReceiveCount", 1))
        return job

    def claim(self, job):
        """Allow one worker to run a job until its ownership expires."""
        now = int(time.time())
        job["owner"] = f"{socket.gethostname()}:{uuid.uuid4().hex}"
        condition = "attribute_not_exists(lease_until) OR lease_until < :now"
        if job["stage"] != "finalize":
            condition = f"#status <> :complete AND ({condition})"
        values = {":owner": job["owner"], ":until": now + self.visibility_seconds, ":now": now, ":running": "running", ":one": 1}
        if job["stage"] != "finalize":
            values[":complete"] = "complete"
        try:
            self.table.update_item(Key=dict(job_id=f"{job['stage']}:{job['job_id']}"),
                                   UpdateExpression="SET #status=:running, #owner=:owner, lease_until=:until, started_at=:now ADD attempts :one",
                                   ConditionExpression=condition, ExpressionAttributeNames={"#status": "status", "#owner": "owner"}, ExpressionAttributeValues=values)
            return True
        except Exception as error:
            if not conditional_failure(error):
                raise
            current = self.table.get_item(Key=dict(job_id=f"{job['stage']}:{job['job_id']}"), ConsistentRead=True).get("Item", {})
            if job.get("receipt"):
                if current.get("status") == "complete":
                    self.delete_message(job)
                else:
                    self.sqs.change_message_visibility(QueueUrl=self.queues[job["stage"]], ReceiptHandle=job["receipt"], VisibilityTimeout=self.retry_seconds)
            return False

    def renew(self, job):
        """Keep a long-running job assigned to this worker."""
        self.table.update_item(Key=dict(job_id=f"{job['stage']}:{job['job_id']}"), UpdateExpression="SET lease_until=:until",
                               ConditionExpression="#owner=:owner AND #status=:running", ExpressionAttributeNames={"#owner": "owner", "#status": "status"},
                               ExpressionAttributeValues={":owner": job["owner"], ":running": "running", ":until": int(time.time()) + self.visibility_seconds})
        if job.get("receipt"):
            self.sqs.change_message_visibility(QueueUrl=self.queues[job["stage"]], ReceiptHandle=job["receipt"], VisibilityTimeout=self.visibility_seconds)

    def progress(self, job, clips):
        """Report uploaded clips without marking the entire match complete."""
        self.table.update_item(Key=dict(job_id=f"{job['stage']}:{job['job_id']}"), UpdateExpression="SET uploaded_clips=:clips",
                               ConditionExpression="#owner=:owner AND #status=:running", ExpressionAttributeNames={"#owner": "owner", "#status": "status"},
                               ExpressionAttributeValues={":owner": job["owner"], ":running": "running", ":clips": clips})

    def complete(self, job, result_uri):
        """Mark a job complete only after uploads and the next submission have succeeded."""
        self.table.update_item(Key=dict(job_id=f"{job['stage']}:{job['job_id']}"), UpdateExpression="SET #status=:complete, result_uri=:uri, lease_until=:zero, finished_at=:now",
                               ConditionExpression="#owner=:owner AND #status=:running", ExpressionAttributeNames={"#owner": "owner", "#status": "status"},
                               ExpressionAttributeValues={":owner": job["owner"], ":running": "running", ":complete": "complete", ":uri": result_uri, ":zero": 0, ":now": int(time.time())})

    def failed(self, job, error):
        """Release a failed job for retry while retaining its error message."""
        try:
            self.table.update_item(Key=dict(job_id=f"{job['stage']}:{job['job_id']}"), UpdateExpression="SET #status=:failed, #error=:error, lease_until=:zero",
                                   ConditionExpression="#owner=:owner AND #status=:running", ExpressionAttributeNames={"#owner": "owner", "#status": "status", "#error": "error"},
                                   ExpressionAttributeValues={":owner": job["owner"], ":running": "running", ":failed": "failed" if job.get("receive_count", 1) >= self.max_attempts else "retry", ":error": str(error)[-12000:], ":zero": 0})
        except Exception as failure:
            if not conditional_failure(failure):
                raise
            return
        if job.get("receipt"):
            self.sqs.change_message_visibility(QueueUrl=self.queues[job["stage"]], ReceiptHandle=job["receipt"], VisibilityTimeout=self.retry_seconds)

    def delete_message(self, job):
        """Remove a completed or duplicate queue message."""
        self.sqs.delete_message(QueueUrl=self.queues[job["stage"]], ReceiptHandle=job["receipt"])

    def enqueue_next(self, job, result, result_uri):
        """Pass uploaded files to the next stage when the run requests the full pipeline."""
        if not job.get("chain") or job["stage"] == STAGES[-1] or result.get("excluded") or not result.get("total_clips", 1):
            return
        stage = STAGES[STAGES.index(job["stage"]) + 1]
        next_job = {name: job[name] for name in ("demo_uri", "etag", "source_id", "chain")}
        next_job.update(stage=stage, job_id=result["demo_sha256"], input_result=result_uri, total_clips=result["total_clips"])
        self.enqueue(next_job)


    def stages_finished(self, stage):
        """Check upstream progress before allowing an empty worker pool to exit."""
        stages = set(STAGES[:STAGES.index(stage) + 1])
        args = dict(ProjectionExpression="#stage, #status", ExpressionAttributeNames={"#stage": "stage", "#status": "status"}, ConsistentRead=True)
        while True:
            page = self.table.scan(**args)
            if any(item.get("stage") in stages and item.get("status") not in ("complete", "failed") for item in page.get("Items", [])):
                return False
            if "LastEvaluatedKey" not in page:
                return True
            args["ExclusiveStartKey"] = page["LastEvaluatedKey"]


    def queues_busy(self, stage):
        """Check queued and running upstream work before considering worker shutdown."""
        names = ["ApproximateNumberOfMessages", "ApproximateNumberOfMessagesNotVisible", "ApproximateNumberOfMessagesDelayed"]
        for upstream in STAGES[:STAGES.index(stage) + 1]:
            counts = self.sqs.get_queue_attributes(QueueUrl=self.queues[upstream], AttributeNames=names)["Attributes"]
            if any(int(counts.get(name, 0)) for name in names):
                return True
        return False


class JobHeartbeat:
    """Keep a running job assigned to its worker during processing and uploads."""

    def __init__(self, jobs, job):
        self.jobs, self.job = jobs, job
        self.stop_event = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._renew, daemon=True)

    def _renew(self):
        interval = min(60, max(1, self.jobs.visibility_seconds // 3))
        while not self.stop_event.wait(interval):
            try:
                self.jobs.renew(self.job)
            except Exception as error:
                self.error = error
                return

    def check(self):
        """Stop uploads and completion if this worker lost ownership."""
        if self.error is not None:
            raise RuntimeError("Lost job ownership or queue visibility") from self.error

    def close(self):
        """Stop and join the renewal thread before releasing the job."""
        self.stop_event.set()
        self.thread.join()
