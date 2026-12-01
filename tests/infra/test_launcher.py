"""Check worker startup and source packaging without launching real instances."""

import subprocess
import tarfile
from pathlib import Path

import pytest
import yaml

from infra.aws import launcher


def test_source_archive_is_reproducible_and_excludes_private_files(tmp_path):
    source = tmp_path / 'project'
    for name, body in [('pyproject.toml', '[project]\nname="test"\n'), ('uv.lock', 'lock'), ('src/CounterStrike/infra/__init__.py', '"""Infrastructure."""'), ('scratch/private.dem', 'secret')]:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    wheel = Path("tools/demoparser2/test.whl")
    (source / wheel.parent).mkdir(parents=True)
    (source / wheel).write_bytes(b"parser")
    a, b = tmp_path / 'a.tar.gz', tmp_path / 'b.tar.gz'
    assert launcher.package_source(source, a) == launcher.package_source(source, b)
    with tarfile.open(a) as archive:
        assert archive.extractfile(wheel.as_posix()).read() == b"parser"
        assert 'src/CounterStrike/infra/__init__.py' in archive.getnames()
        assert not any(name.startswith('scratch/') for name in archive.getnames())
        assert not any(name.startswith('.git/') for name in archive.getnames())


def test_start_workers_uses_shared_worker_entry_and_autodown(monkeypatch):
    calls = []
    config = dict(region='us-east-1', workers={name:dict(count=1, resources=dict(instance_type='test', image_id='ami-test')) for name in ['preprocess','render','postprocess','annotate','pack']})
    run = dict(name='run', source_uri='s3://dataset-test/source.tar.gz', stages=['preprocess','render','postprocess','annotate','pack'])
    def command(args, **kwargs):
        if args[1] == 'launch':
            calls.append((args, yaml.safe_load(Path(args[2]).read_text())))
    monkeypatch.setattr(launcher.subprocess, 'run', command)
    config['workers']['render']['count'] = 2
    assert len(launcher.start_workers(config, run, 's3://dataset-test/settings/run.json')) == 6
    assert [Path(command[2]).stem for command, _ in calls] == ['preprocess-0', 'render-0', 'postprocess-0', 'annotate-0', 'pack-0', 'render-1']
    for command, task in calls:
        assert '--down' in command and '--detach-run' in command and '--retry-until-up' in command
        assert 'python -m infra.aws.worker' in task['run']
        assert 'git pull' not in task['setup']
        assert '--no-dev' in task['setup']
    assert 'docker build' not in calls[0][1]['setup']
    assert 'docker build' in calls[1][1]['setup']
    assert 'libegl-mesa0' in calls[3][1]['setup']
    assert 'libegl-mesa0' not in calls[2][1]['setup']
    assert 'docker build' not in calls[2][1]['setup']


def test_launch_failure_cleans_up_started_machines(monkeypatch):
    calls = []
    config = dict(region='us-east-1', workers=dict(render=dict(count=2, resources={})))
    def command(args, **kwargs):
        calls.append(args)
        if args[1] == 'launch' and len(calls) == 2:
            raise subprocess.CalledProcessError(1, args)
    monkeypatch.setattr(launcher.subprocess, 'run', command)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.start_workers(config, dict(name='run', stages=['render'], source_uri='s3://bucket/source'), 's3://bucket/run')
    names = [command[command.index('--cluster')+1] for command in calls[:-1]]
    assert calls[-1] == ['sky','down','--yes',*names]


def test_regional_workers_use_one_run_and_queue_region(monkeypatch):
    pools = [
        {"count": 1, "resources": {"image_id": "ami-east1", "use_spot": True}},
        {"count": 1, "region": "us-east-2", "resources": {"image_id": "ami-east2", "use_spot": True}},
        {"count": 1, "region": "eu-central-1", "resources": {"image_id": "ami-europe", "use_spot": False}},
    ]
    config = {"region": "us-east-1", "workers": {"render": pools[0]}, "regional_workers": {"render": pools[1:]}}
    run = {"name": "run", "stages": ["render"], "source_uri": "s3://bucket/source.tar.gz"}
    uri = "s3://bucket/settings/run.json"
    started = []

    def request(commands, stopping):
        started.extend(yaml.safe_load(Path(command[2]).read_text()) for command in commands)

    monkeypatch.setattr(launcher, "launch_worker_requests", request)
    with launcher.request_workers(config, run, uri, 3) as launches:
        for launch in launches:
            launch.result()

    assert {task["resources"]["region"] for task in started} == {"us-east-1", "us-east-2", "eu-central-1"}
    assert all(f"--run_uri {uri} --region us-east-1" in task["run"] for task in started)
    assert all(task["file_mounts"] == {"/tmp/counterstrike-source.tar.gz": run["source_uri"]} for task in started)


def test_launcher_discovers_raw_demos_and_can_resubmit_without_duplicate_job_records(aws, tmp_path, monkeypatch):
    aws.s3.put_object(Bucket='dataset-test', Key='demos/a.dem', Body=b'demo')
    infra = yaml.safe_load(launcher.DEFAULT_CONFIG.read_text())
    for pool in infra['workers'].values():
        pool['count'] = 0
    config = tmp_path / 'aws.yaml'
    config.write_text(yaml.safe_dump(infra))
    monkeypatch.setattr(launcher, 'start_workers', lambda *args: [])
    first = launcher.launch('s3://dataset-test/demos/', 's3://dataset-test/submitted', 'all', Path('configs/dataset/pipeline.yaml'), config)
    second = launcher.launch('s3://dataset-test/demos/', 's3://dataset-test/submitted', 'all', Path('configs/dataset/pipeline.yaml'), config)
    assert first['submitted'] == second['submitted'] == 1
    run = aws.storage.read_json(first['run_uri'])
    table = aws.session.resource('dynamodb').Table(run['table'])
    assert table.scan()['Count'] == 1
    assert 's3://dataset-test/demos/a.dem' in table.scan()['Items'][0]['payload']


def test_missing_skypilot_is_reported_before_creating_cloud_resources(aws, tmp_path, monkeypatch):
    infra = yaml.safe_load(launcher.DEFAULT_CONFIG.read_text())
    for pool in infra['workers'].values():
        pool['resources']['image_id'] = 'ami-test'
    path = tmp_path/'aws.yaml'
    path.write_text(yaml.safe_dump(infra))
    monkeypatch.setattr(launcher.shutil, 'which', lambda *args: None)
    monkeypatch.setattr(launcher, 'create_resources', lambda *args: pytest.fail('Must validate the launcher first'))
    with pytest.raises(RuntimeError, match='SkyPilot'):
        launcher.launch('s3://dataset-test/demos/', 's3://dataset-test/run', 'all', Path('configs/dataset/pipeline.yaml'), path)


def test_configured_hub_destination_adds_upload_pool_without_serializing_token(aws, tmp_path, monkeypatch):
    monkeypatch.setenv('HF_TOKEN', 'test-token-not-for-settings')
    aws.s3.put_object(Bucket='dataset-test', Key='demos/a.dem', Body=b'demo')
    infra = yaml.safe_load(launcher.DEFAULT_CONFIG.read_text())
    for pool in infra['workers'].values():
        pool['count'] = 0
    config = tmp_path / 'aws.yaml'
    config.write_text(yaml.safe_dump(infra))
    upload = tmp_path / 'upload.yaml'
    upload.write_text(yaml.safe_dump(dict(repo_id='test/dataset', token_secret='dataset-upload-token')))
    monkeypatch.setattr(launcher, 'start_workers', lambda *a: [])
    result = launcher.launch('s3://dataset-test/demos/', 's3://dataset-test/hub-run', 'all', Path('configs/dataset/pipeline.yaml'), config, upload)
    run = aws.storage.read_json(result['run_uri'])
    assert run['stages'][-1] == 'upload'
    assert run['upload']['repo_id'] == 'test/dataset'
    assert 'test-token-not-for-settings' not in str(run)


def test_upload_pool_installs_hub_client_without_game_setup(monkeypatch):
    calls = []
    def command(args, **kwargs):
        if args[1] == 'launch':
            calls.append(yaml.safe_load(Path(args[2]).read_text()))
    monkeypatch.setattr(launcher.subprocess, 'run', command)
    config = dict(region='us-east-1', workers=dict(upload=dict(count=1, resources=dict(instance_type='m7i.xlarge', image_id='ami-test'))))
    launcher.start_workers(config, dict(name='run', source_uri='s3://test/source.tar.gz', stages=['upload']), 's3://test/settings/run.json')
    assert '--extra upload' in calls[0]['setup']
    assert 'docker build' not in calls[0]['setup']
    assert 'libegl' not in calls[0]['setup']
    assert '--stage upload' in calls[0]['run']
