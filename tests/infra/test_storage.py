"""Check exact transfers, partial captures and completed-result publication."""

from pathlib import Path

import pytest
import yaml

from dataset.postprocessing.verification.clip_verifier import ClipVerifier
from pipeline import CONFIG_FILES


def test_release_settings_keep_the_audio_threshold_numeric_on_the_worker(aws, tmp_path):
    verification = {"decoder": "cpu", "fps": 32, "audio_silence_amplitude": 0.00001}
    configs = {name: aws.storage.write_config(name, verification if name == "verification_config" else {}) for name in CONFIG_FILES}
    pipeline_path = aws.storage.download_config({"pipeline": {}, "configs": configs}, tmp_path)
    worker_config = yaml.safe_load(pipeline_path.read_text())
    assert ClipVerifier(worker_config["verification_config"]).config == verification


def test_discovers_demos_and_detects_replaced_sources(aws):
    aws.s3.put_object(Bucket="dataset-test", Key="demos/a.dem", Body=b"demo")
    aws.s3.put_object(Bucket="dataset-test", Key="demos/notes.txt", Body=b"notes")
    first = aws.storage.list_demos("s3://dataset-test/demos/")
    assert len(first) == 1
    aws.s3.put_object(Bucket="dataset-test", Key="demos/a.dem", Body=b"replacement")
    second = aws.storage.list_demos("s3://dataset-test/demos/")
    assert first[0]["source_id"] != second[0]["source_id"]


def test_clip_upload_preserves_all_modalities_and_uploads_metadata_last(aws, tmp_path, monkeypatch):
    clip = tmp_path / "dataset/clips/map=de_dust2/match=123/round=000/pov=00"
    clip.mkdir(parents=True)
    files = ["rgb.mp4", "audio.flac", "poses.parquet", "cameras.parquet", "depth.mkv", "metadata.json"]
    for name in files:
        (clip / name).write_bytes(name.encode())
    order = []
    original = aws.storage.upload_file
    def upload(path, key):
        order.append(Path(path).name)
        return original(path, key)
    monkeypatch.setattr(aws.storage, "upload_file", upload)
    aws.storage.upload_clip(tmp_path, clip, "job")
    assert order[-1] == "metadata.json"
    restored = tmp_path / "restored"
    aws.storage.restore_partial_capture("job", restored)
    for name in files:
        assert (restored / clip.relative_to(tmp_path) / name).read_bytes() == (clip / name).read_bytes()


def test_corrupt_transfer_is_rejected_and_no_partial_file_is_exposed(aws, tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"exact")
    uri = aws.storage.upload_file(source, "file")
    aws.s3.put_object(Bucket="dataset-test", Key="run/file", Body=b"wrong", Metadata={"sha256": "invalid"})
    with pytest.raises(ValueError, match="Downloaded file differs"):
        aws.storage.download(uri, tmp_path / "target")
    assert not (tmp_path / "target").exists()
    assert not list(tmp_path.glob("*.download"))


def test_upload_failure_does_not_publish_a_result(aws, tmp_path, monkeypatch):
    (tmp_path / "file").write_bytes(b"closed")
    def fail(*args, **kwargs):
        raise OSError("upload interrupted")
    monkeypatch.setattr(aws.storage, "upload_file", fail)
    with pytest.raises(OSError):
        aws.storage.upload_result(tmp_path, dict(stage="render", job_id="a"), {})
    assert "Contents" not in aws.s3.list_objects_v2(Bucket="dataset-test", Prefix="run/jobs/render/a/result.json")


def test_stage_result_cannot_write_outside_workspace(aws, tmp_path):
    uri = aws.storage.write_json("bad.json", dict(result={}, files=[dict(path="../escape", uri="s3://dataset-test/file")]))
    with pytest.raises(ValueError, match="outside"):
        aws.storage.download_result(uri, tmp_path)


def test_metadata_finalizer_ignores_incomplete_uploads(aws, tmp_path):
    source = tmp_path / "metadata.parquet"
    source.write_bytes(b"metadata")
    aws.storage.upload_file(source, "match-results/map=de_dust2/match=incomplete/matches.parquet")
    target = tmp_path / "dataset"
    aws.storage.download_match_metadata(target)
    assert not target.exists()


def test_annotation_stage_reuses_unchanged_recordings_in_s3(aws, tmp_path):
    clip = tmp_path / 'dataset/clips/map=de_dust2/match=abc/round=000/pov=00'
    clip.mkdir(parents=True)
    (clip / 'rgb.mp4').write_bytes(b'video')
    rendered = aws.storage.upload_result(tmp_path, dict(stage='render', job_id='abc'), {})
    previous = aws.storage.read_json(rendered)['files'][0]['uri']
    annotation = clip / 'annotations'
    annotation.mkdir()
    (annotation / 'masks.mkv').write_bytes(b'masks')
    result = aws.storage.upload_result(tmp_path, dict(stage='annotate', job_id='abc', input_result=rendered), {})
    files = {item['path']: item['uri'] for item in aws.storage.read_json(result)['files']}
    assert files[(clip / 'rgb.mp4').relative_to(tmp_path).as_posix()] == previous
    assert '/jobs/annotate/' in files[(annotation / 'masks.mkv').relative_to(tmp_path).as_posix()]
    assert not aws.s3.list_objects_v2(Bucket='dataset-test', Prefix='run/jobs/annotate/abc/files/dataset/clips/map=de_dust2/match=abc/round=000/pov=00/rgb.mp4').get('Contents')
