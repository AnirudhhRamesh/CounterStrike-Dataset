"""Check that QA and packing remain separate from annotation generation."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from dataset.postprocessing import postprocessor as module
from dataset.postprocessing.postprocessor import DatasetPostprocessor
from dataset.utils import write_json


@pytest.mark.parametrize('poses,accepted', [(False, True), (True, True), (True, False), (False, False)])
def test_qa_and_packing_preserve_outputs_and_resume(tmp_path, monkeypatch, poses, accepted):
    config = dict(verification_config='unused', seed=42)
    public = tmp_path / 'public'
    processor = DatasetPostprocessor(tmp_path, config)
    match = processor.dataset / 'clips/map=de_dust2/match=abc'
    row = dict(match_id='abc', map='de_dust2', demo_path='input.dem', total_clips=2)
    write_json(match / 'capture.json', dict(row=row, render_config=dict(capture_poses=poses, capture_depth=poses), captured_frames=96))
    clips = pd.DataFrame(dict(round_idx=[0], num_frames=[32], duration_seconds=[1.]))
    if not accepted:
        clips = clips.iloc[:0]
    steps = []
    verifier = SimpleNamespace(clips=clips, verify=lambda *a, **k: steps.append('qa'), write_reports=lambda *a: steps.append('reports'))
    def write_manifests(*args, **kwargs):
        steps.append('manifests')
        path = processor.dataset / 'metadata/clips.parquet'
        path.parent.mkdir(parents=True, exist_ok=True)
        clips.assign(match_id='abc').to_parquet(path, index=False)
        return dict(included_rounds=int(accepted), excluded_rounds=1, included_clips=int(accepted), flagged_clips=1)
    verifier.write_manifests = write_manifests
    monkeypatch.setattr(module, 'ClipVerifier', lambda _: verifier)
    def write_labels(dataset, output, map_name, match_id, rounds, *, include_poses):
        assert (dataset, output) == (processor.dataset, public)
        assert (map_name, match_id, list(rounds), include_poses) == ('de_dust2', 'abc', [0], poses)
        steps.append('labels')

    def pack(dataset, output, **kwargs):
        assert (dataset, output) == (processor.dataset, public)
        steps.append(('pack', kwargs['modalities']))

    monkeypatch.setattr(module, 'write_release_labels', write_labels)
    monkeypatch.setattr(module, 'pack_webdataset', pack)
    monkeypatch.setattr(module, 'compute_normalization_stats', lambda *a: dict(frames=32))
    monkeypatch.setattr(module, 'save_match_metadata', lambda *a, **k: steps.append('metadata'))
    result = processor.process_match(match)
    assert steps == ['qa', 'reports', 'manifests']
    assert not public.exists()
    assert result['verified_frames'] == (32 if accepted else 0)
    assert result['verified_pov_hours'] == (1 / 3600 if accepted else 0)
    assert result['captured_frames'] == 96
    before = steps.copy()
    assert processor.process_match(match) == result
    assert steps == before
    assert not (tmp_path / 'completed/abc.json').exists()

    write_json(match / 'annotations.json', dict(timings=dict(masks_seconds=1.0) if poses else {}))
    visibility = 'annotations/map=de_dust2/match=abc/visibility.parquet'
    if accepted:
        (processor.dataset / visibility).parent.mkdir(parents=True)
        (processor.dataset / visibility).write_bytes(b'visibility')
    assert not public.exists()

    packed = processor.pack_match(match, public)
    assert steps == before + (['labels', ('pack', ['depth', 'masks'] if poses else [])] if accepted else []) + ['metadata']
    if accepted:
        assert (public / visibility).read_bytes() == b'visibility'
        assert (processor.dataset / visibility).read_bytes() == b'visibility'
    else:
        assert not public.exists()
    assert packed['included_clips'] == int(accepted)
    before = steps.copy()
    assert processor.pack_match(match, public) == packed
    assert steps == before
    assert json.loads((tmp_path / 'completed/abc.json').read_text()) == packed
