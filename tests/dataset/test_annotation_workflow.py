"""Check asset selection, mask inputs and player box projection."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from dataset.annotations import annotate_dataset
from dataset.annotations.annotate_dataset import DataAnnotator
from dataset.annotations.assets import export, map_geometry
from dataset.annotations.assets.export import prepare_mask_assets
from dataset.annotations.masks import masks
from dataset.annotations.masks.visibility import project_players
from dataset.utils import write_json


@pytest.mark.parametrize("position, expected", [
    ((0, -1000), []),
    ((8, -45), [[1220, 183, 1280, 720]]),
    ((10, 0), [[0, 0, 1280, 720]]),
    ((200, 0), [[598, 339, 682, 527]]),
    ((-100, 0), []),
], ids=["off-screen beside camera", "near screen edge", "fills image", "in front", "behind camera"])
def test_project_players_clips_near_plane_crossings(position, expected):
    observer = SimpleNamespace(player_id=0, team_num=2, pitch=0, yaw=0, active_weapon_id=0, zoom_level=0,
                               pos_x=0, pos_y=0, pos_z=0, eye_offset_x=0, eye_offset_y=0, eye_offset_z=64)
    target = SimpleNamespace(player_id=9, team_num=3, player_alive=True, duck_amount=0,
                             pos_x=position[0], pos_y=position[1], pos_z=0)
    config = dict(standing_height=72, crouching_height=54, player_half_width=16)
    boxes = project_players(observer, [target], Mock(), {"weapons": {}}, 1280, 720, [], config)
    assert [row["bbox"] for row in boxes] == expected


@pytest.mark.parametrize('matching', [True, False])
def test_supplied_assets_must_match_captured_build(tmp_path, matching):
    build = dict(patch_version='1.41.9.0', source_revision='123')
    match = tmp_path / 'dataset/clips/map=de_dust2/match=abc'
    write_json(match / 'metadata.json', dict(game_builds=[build]))
    assets = tmp_path / 'assets'
    write_json(assets / 'assets.json', dict(game_build=build if matching else dict(build, source_revision='456')))
    asset_paths = {build['patch_version']: str(assets)}
    row = dict(map='de_dust2', match_id='abc')
    if matching:
        assert prepare_mask_assets(tmp_path, match, row, {}, asset_paths, None, clips=pd.DataFrame()) == assets
    else:
        with pytest.raises(ValueError, match='differ from the captured game build'):
            prepare_mask_assets(tmp_path, match, row, {}, asset_paths, None, clips=pd.DataFrame())


def test_mask_generation_preserves_clip_order_output_paths_and_workers(tmp_path, monkeypatch):
    match = tmp_path / 'match'
    write_json(match / 'metadata.json', dict(map='de_dust2'))
    clips = pd.DataFrame(dict(round_idx=[3, 1], pov_idx=[8, 2]))
    expected = [match / 'round=003/pov=08', match / 'round=001/pov=02']
    draw = Mock(return_value=[path / 'annotations' for path in expected])
    monkeypatch.setattr(masks, 'render_mask_clips', draw)
    annotator = DataAnnotator(mask_workers=3)
    status = Mock()
    assert annotator.generate_masks(match, clips, Path('assets'), on_status=status) == draw.return_value
    draw.assert_called_once_with(expected, Path('assets'), Path('assets/maps/de_dust2.mesh'),
                                 output_paths=[path / 'annotations' for path in expected], workers=3, on_status=status)


@pytest.mark.parametrize("stage", ["all", "boxes", "masks"])
@pytest.mark.parametrize('included', [False, True])
def test_annotate_existing_match_does_not_change_capture_or_qa(tmp_path, monkeypatch, stage, included):
    match = tmp_path / 'dataset/clips/map=de_dust2/match=abc'
    row = dict(map='de_dust2', match_id='abc', demo_sha256='a' * 64, demo_path='input.dem', total_clips=3)
    write_json(match / 'capture.json', dict(row=row, render_config=dict(capture_poses=True)))
    write_json(match / 'verification.json', dict(included_rounds=[1] if included else []))
    planned = pd.DataFrame(dict(round_idx=[1, 2, 3], pov_idx=[3, 5, 7]))
    planned.to_parquet(match / 'clips.parquet')
    planned.assign(status=['complete', 'complete', 'pending']).to_parquet(match / 'render.parquet')
    metadata = tmp_path / 'dataset/metadata'
    metadata.mkdir()
    accepted = planned.iloc[:int(included)].assign(match_id='abc')
    accepted.to_parquet(metadata / 'clips.parquet', index=False)
    before = {name: (match / name).read_bytes() for name in ('capture.json', 'verification.json', 'clips.parquet', 'render.parquet')}
    annotator = DataAnnotator()
    prepare = Mock(return_value=tmp_path / 'assets')
    draw = Mock()
    boxes_method = Mock()
    monkeypatch.setattr(annotate_dataset, 'prepare_mask_assets', prepare)
    monkeypatch.setattr(annotator, 'generate_masks', draw)
    monkeypatch.setattr(annotate_dataset, 'generate_boxes', boxes_method)
    result = annotator.annotate_dataset(tmp_path, match, stage=stage)
    boxes = stage in ("all", "boxes")
    draw_masks = stage in ("all", "masks")
    assert result['match_id'] == 'abc'
    assert prepare.call_count == int(included and draw_masks)
    assert draw.call_count == int(included and draw_masks)
    if included and draw_masks:
        pd.testing.assert_frame_equal(draw.call_args.args[1], accepted)
        pd.testing.assert_frame_equal(prepare.call_args.kwargs['clips'], accepted)
    assert boxes_method.call_count == int(boxes and included)
    if boxes and included:
        assert boxes_method.call_args.args[2] == {'abc': 'input.dem'}
        expected_mesh = tmp_path / 'assets/maps/de_dust2.mesh' if draw_masks else None
        assert boxes_method.call_args.kwargs['map_mesh'] == expected_mesh
    assert not (tmp_path / 'processing/abc.parquet').exists()
    assert (match / 'annotations.json').exists()
    assert before == {name: (match / name).read_bytes() for name in before}


@pytest.mark.parametrize("cached_geometry", [False, True])
def test_mask_assets_fetch_tools_only_when_geometry_is_missing(tmp_path, monkeypatch, cached_geometry):
    build = dict(patch_version="1.41.9.0", source_revision="123", client_version=1234)
    row = dict(map="de_dust2", match_id="abc")
    match = tmp_path / "dataset/clips/map=de_dust2/match=abc"
    write_json(match / "metadata.json", dict(game_builds=[build]))
    clips = pd.DataFrame(dict(round_idx=[1], pov_idx=[3]))
    if cached_geometry:
        write_json(tmp_path / "map-geometry/de_dust2/1234/manifest.json", {})

    monkeypatch.setattr(export, "read_game_build", Mock(return_value=build))
    setup = Mock()
    geometry = Mock()
    monkeypatch.setattr(export, "setup_tools", setup)
    monkeypatch.setattr(map_geometry, "generate_map_geometry", geometry)

    def save_assets(_match, _game, assets, _settings, *, maps, pose_paths, show_progress):
        assert maps == ["de_dust2"]
        assert pose_paths == [match / "round=001/pov=03/poses.parquet"]
        assert not show_progress
        write_json(assets / "assets.json", dict(game_build=build))

    save = Mock(side_effect=save_assets)
    monkeypatch.setattr(export, "export_assets", save)
    for _ in range(2):
        prepare_mask_assets(tmp_path, match, row, dict(game={}), {}, None, clips=clips, show_progress=False)
    assert save.call_count == 1
    assert setup.call_count == geometry.call_count == int(not cached_geometry)


@pytest.mark.parametrize("included", [False, True])
def test_reasonings_can_run_without_boxes_or_masks(tmp_path, monkeypatch, included):
    match = tmp_path / "dataset/clips/map=de_dust2/match=abc"
    row = dict(map="de_dust2", match_id="abc")
    write_json(match / "capture.json", dict(row=row, render_config=dict(capture_poses=True)))
    metadata = tmp_path / "dataset/metadata"
    metadata.mkdir()
    clips = pd.DataFrame(dict(match_id=["abc", "different"], round_idx=[1, 2], pov_idx=[3, 4]))
    clips.iloc[0 if included else 1:].to_parquet(metadata / "clips.parquet", index=False)

    prepare = Mock()
    monkeypatch.setattr(annotate_dataset, "prepare_mask_assets", prepare)
    annotator = DataAnnotator()
    if included:
        with pytest.raises(NotImplementedError, match="Not implemented yet"):
            annotator.annotate_dataset(tmp_path, match, stage="reasonings")
    else:
        result = annotator.annotate_dataset(tmp_path, match, stage="reasonings")
        assert result["timings"] == {}

    prepare.assert_not_called()
