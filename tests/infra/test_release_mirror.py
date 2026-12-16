"""Check release isolation, repeatable mirroring and metadata ordering."""

import hashlib
from pathlib import Path

import pytest

from infra.aws.storage import ensure_release_bucket, publish_metadata
from infra.huggingface.mirror import S3Mirror


class Uploader:
    def __init__(self):
        self.files = {}
        self.calls = []
        self.fail = False

    def upload_folder(self, root):
        if self.fail:
            raise OSError('Hub unavailable')
        files = {path.relative_to(root).as_posix(): path.read_bytes() for path in Path(root).rglob('*') if path.is_file()}
        self.calls.append(files)
        self.files.update(files)


def put(aws, name, body):
    aws.s3.put_object(Bucket='dataset-test', Key='release/' + name, Body=body, Metadata=dict(sha256=hashlib.sha256(body).hexdigest()))


def ready(aws, tmp_path, body=b'metadata'):
    path = tmp_path / 'metadata/clips.parquet'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    publish_metadata(aws.storage, 's3://dataset-test/release', tmp_path, [path])


def test_release_bucket_created_once_and_kept_private(aws):
    ensure_release_bucket('s3://release-test', aws.s3, 'us-east-1')
    ensure_release_bucket('s3://release-test', aws.s3, 'us-east-1')
    config = aws.s3.get_public_access_block(Bucket='release-test')['PublicAccessBlockConfiguration']
    assert all(config.values())


def test_pack_only_publishes_public_files(aws, tmp_path):
    root = tmp_path / 'dataset'
    relative = Path('map=de_dust2/match=0123456789')
    paths = ['shards/' + str(relative) + '/000000.tar', 'labels/' + str(relative) + '/actions.parquet',
             'annotations/' + str(relative) + '/visibility.parquet', 'clips/' + str(relative) + '/capture.json',
             'annotations/' + str(relative) + '/assets/models.json', 'metadata/clips.parquet', 'match-results/' + str(relative) + '/complete.json']
    for name in paths:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'file')
    aws.storage.upload_result(tmp_path, dict(stage='pack', job_id='id'), {}, release='s3://dataset-test/release')
    keys = [item['Key'].removeprefix('release/') for item in aws.s3.list_objects_v2(Bucket='dataset-test', Prefix='release/')['Contents']]
    assert sorted(keys) == sorted(paths[:3])


def test_mirror_resumes_and_copies_changes_without_duplicate_uploads(aws, tmp_path):
    put(aws, 'shards/custom.tar', b'first')
    ready(aws, tmp_path)
    uploader = Uploader()
    config = dict(repo_id='test/dataset')
    mirror = S3Mirror('s3://dataset-test/release', config, aws.storage, uploader=uploader)
    assert mirror.sync_once()['metadata_ready']
    assert list(uploader.calls[0]) == ['shards/custom.tar']
    assert 'metadata/clips.parquet' in uploader.calls[1]
    assert 'release.json' in uploader.calls[1]
    calls = len(uploader.calls)
    assert mirror.sync_once()['uploaded_files'] == 0
    restarted = S3Mirror('s3://dataset-test/release', config, aws.storage, uploader=uploader)
    assert restarted.sync_once()['uploaded_files'] == 0
    assert len(uploader.calls) == calls
    put(aws, 'shards/custom.tar', b'changed')
    assert restarted.sync_once()['uploaded_files'] == 1
    assert uploader.files['shards/custom.tar'] == b'changed'


def test_failed_upload_does_not_advance_checkpoint_or_metadata(aws, tmp_path):
    put(aws, 'shards/a.tar', b'shard')
    ready(aws, tmp_path)
    uploader = Uploader()
    uploader.fail = True
    mirror = S3Mirror('s3://dataset-test/release', dict(repo_id='test/dataset'), aws.storage, uploader=uploader)
    with pytest.raises(OSError):
        mirror.sync_once()
    assert not mirror.completed
    assert not uploader.calls
    uploader.fail = False
    assert mirror.sync_once()['metadata_ready']


def test_metadata_waits_for_all_mirror_workers(aws, tmp_path):
    names = {}
    for index in range(20):
        name = f'shards/{index}.tar'
        owner = int(hashlib.sha256(name.encode()).hexdigest(), 16) % 2
        names.setdefault(owner, name)
    for name in names.values():
        put(aws, name, b'shard')
    ready(aws, tmp_path)
    uploader = Uploader()
    config = dict(repo_id='test/dataset')
    zero = S3Mirror('s3://dataset-test/release', config, aws.storage, 0, 2, uploader)
    one = S3Mirror('s3://dataset-test/release', config, aws.storage, 1, 2, uploader)
    assert not zero.sync_once()['metadata_ready']
    assert 'metadata/clips.parquet' not in uploader.files
    one.sync_once()
    assert zero.sync_once()['metadata_ready']
    assert 'metadata/clips.parquet' in uploader.files


def test_metadata_replacement_waits_for_new_release_description(aws, tmp_path):
    put(aws, 'shards/a.tar', b'shard')
    ready(aws, tmp_path)
    uploader = Uploader()
    mirror = S3Mirror('s3://dataset-test/release', dict(repo_id='test/dataset'), aws.storage, uploader=uploader)
    mirror.sync_once()
    put(aws, 'metadata/clips.parquet', b'new')
    assert not mirror.sync_once()['metadata_ready']
    assert uploader.files['metadata/clips.parquet'] == b'metadata'
    ready(aws, tmp_path, b'new')
    assert mirror.sync_once()['metadata_ready']
    assert uploader.files['metadata/clips.parquet'] == b'new'


def test_release_reuses_s3_copy_for_unchanged_public_tables(aws, tmp_path, monkeypatch):
    relative = Path('dataset/labels/map=de_dust2/match=0123456789/actions.parquet')
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(b'labels')
    previous = aws.storage.upload_result(tmp_path, dict(stage='postprocess', job_id='id'), {})
    copied = []
    original = aws.s3.copy
    def copy(*args, **kwargs):
        copied.append(args)
        return original(*args, **kwargs)
    monkeypatch.setattr(aws.s3, 'copy', copy)
    aws.storage.upload_result(tmp_path, dict(stage='pack', job_id='id', input_result=previous), {}, release='s3://dataset-test/release')
    assert len(copied) == 1
    assert aws.s3.get_object(Bucket='dataset-test', Key='release/labels/map=de_dust2/match=0123456789/actions.parquet')['Body'].read() == b'labels'


def test_continuous_mirror_picks_up_new_release_files(aws, monkeypatch):
    from infra.huggingface import mirror
    uploader = Uploader()
    monkeypatch.setattr(mirror, 'create_uploader', lambda *a: uploader)
    put(aws, 'shards/first.tar', b'first')
    sleeps = []
    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 1:
            put(aws, 'shards/second.tar', b'second')
        else:
            raise KeyboardInterrupt
    monkeypatch.setattr(mirror.time, 'sleep', sleep)
    run = dict(release='s3://dataset-test/release', upload=dict(repo_id='test/dataset', poll_seconds=1))
    with pytest.raises(KeyboardInterrupt):
        mirror.watch_release(run, aws.storage)
    assert uploader.files == {'shards/first.tar': b'first', 'shards/second.tar': b'second'}
