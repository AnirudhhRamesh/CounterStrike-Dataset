"""Use the folder uploader without interpreting dataset matches or batching commits."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml

from infra.huggingface.upload import HuggingFaceUploader, upload_dataset


@pytest.mark.parametrize("issue", [None, "missing shard", "private file"])
def test_mirrors_release_folder_with_sdk_defaults(tmp_path, issue):
    source = tmp_path / 'release'
    shard = Path('media/my-rounds.tar')
    (source / 'indexes').mkdir(parents=True)
    pd.DataFrame({'file': [shard.as_posix()]}).to_parquet(source / 'indexes/shards.parquet', index=False)
    if issue != 'missing shard':
        (source / shard).parent.mkdir(parents=True)
        (source / shard).write_bytes(b'shard')
    if issue == 'private file':
        (source / 'clips').mkdir()
        (source / 'clips/verification.json').write_text('{}')
    (source / 'collection-notes.md').write_text('Researcher-supplied dataset notes')
    (source / 'release.json').write_text('{}')
    config = tmp_path / 'upload.yaml'
    config.write_text(yaml.safe_dump(dict(repo_id='test/dataset', revision='main')))
    api = Mock()
    if issue is not None:
        with pytest.raises(ValueError, match='Missing or invalid release shard|Unexpected file in release folder'):
            upload_dataset(source, config, api=api)
        api.upload_folder.assert_not_called()
        return

    upload_dataset(source, config, api=api)
    api.upload_folder.assert_called_once_with(repo_id='test/dataset', repo_type='dataset', revision='main',
                                              folder_path=str(source), commit_message='Sync release files')
    api.create_commit.assert_not_called()
    api.preupload_lfs_files.assert_not_called()


def test_unset_repository_stops_before_upload():
    api = Mock()
    with pytest.raises(ValueError, match='repo_id'):
        HuggingFaceUploader(dict(repo_id=None), api=api)
    api.upload_folder.assert_not_called()


def test_upload_entry_does_not_construct_pipeline(tmp_path, monkeypatch, capsys):
    import importlib.util
    import json
    import sys
    import infra.huggingface.upload as module
    spec = importlib.util.spec_from_file_location('generate_dataset_entry', Path('scripts/generate_dataset.py'))
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    monkeypatch.setattr(entry.DatasetPipeline, '__init__', lambda *a: pytest.fail('Must not process'))
    monkeypatch.setattr(module, 'upload_dataset', lambda dataset, config: dict(source=str(dataset)))
    monkeypatch.setattr(sys, 'argv', ['generate_dataset.py', '--stage', 'upload', '--output', str(tmp_path)])
    entry.main()
    assert json.loads(capsys.readouterr().out)['source'] == str(tmp_path / 'dataset')


def test_local_generation_uploads_the_dataset_folder(tmp_path, monkeypatch):
    import importlib.util
    import sys
    import infra.huggingface.upload as module
    spec = importlib.util.spec_from_file_location('generate_dataset_entry', Path('scripts/generate_dataset.py'))
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)

    output = tmp_path / 'run'
    demo = tmp_path / 'sample.dem'
    demo.touch()
    upload_config = tmp_path / 'upload.yaml'
    upload_config.write_text('repo_id: test/dataset\n')
    shard = Path('shards/map=de_dust2/match=0123456789/000000.tar')

    class Pipeline:
        def __init__(self, run, config):
            assert Path(run) == output
            self.work = output / 'work'
            self.dataset = output / 'dataset'

        def run(self, demos, *, stage):
            for path in (self.dataset / shard, self.dataset / 'release.json',
                         self.work / 'dataset/clips/map=de_dust2/match=0123456789/capture.json'):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'fixture')
            return dict(elapsed_seconds=1)

    upload = Mock(return_value=dict(repo_id='test/dataset'))
    monkeypatch.setattr(entry, 'DatasetPipeline', Pipeline)
    monkeypatch.setattr(module, 'upload_dataset', upload)
    monkeypatch.setattr(sys, 'argv', ['generate_dataset.py', '--demos', str(demo), '--output', str(output), '--upload_config', str(upload_config)])
    entry.main()
    upload.assert_called_once_with(output / 'dataset', upload_config)
    assert (output / 'dataset' / shard).is_file()
    assert (output / 'work/dataset/clips').is_dir()
    assert not (output / 'dataset/clips').exists()


def test_private_processing_directory_is_not_uploaded(tmp_path):
    config = tmp_path / 'upload.yaml'
    config.write_text(yaml.safe_dump(dict(repo_id='test/dataset')))
    api = Mock()
    with pytest.raises(ValueError, match='prepared release directory'):
        upload_dataset(tmp_path, config, api=api)
    api.upload_folder.assert_not_called()
