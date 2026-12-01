"""Provide isolated AWS services for local/cloud handoff tests."""

from types import SimpleNamespace

import boto3
import pytest
from moto import mock_aws

from infra.aws.jobs import Jobs, create_resources
from infra.aws.storage import S3Storage


@pytest.fixture
def aws():
    with mock_aws():
        session = boto3.Session(region_name="us-east-1")
        s3, sqs = session.client("s3"), session.client("sqs")
        s3.create_bucket(Bucket="dataset-test")
        queues, table = create_resources(sqs, session.resource("dynamodb"), "test")
        jobs = Jobs(sqs, session.resource("dynamodb").Table(table), queues, retry_seconds=0)
        yield SimpleNamespace(s3=s3, sqs=sqs, jobs=jobs, storage=S3Storage("s3://dataset-test/run", s3), session=session)
