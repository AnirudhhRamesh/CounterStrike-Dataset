"""Check mask separation, occlusion and lossless video output."""

import importlib.util
import json
import shutil
import struct
import sys
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

moderngl = pytest.importorskip("moderngl")

from dataset.labels.masks import mask_label_map, split_mask_labels
from dataset.annotations.masks.mask_models import bone_matrices, load_model  # noqa: E402
from dataset.annotations.masks.masks import (  # noqa: E402
    DROPPED_WEAPON_COLOR,
    PLAYER_COLORS,
    MaskRenderer,
    render_mask_clips,
    render_masks,
)


@pytest.fixture
def captured_clip(tmp_path):
    try:
        context = moderngl.create_standalone_context(backend="egl")
    except Exception as error:
        pytest.skip(f"EGL is unavailable: {error}")
    context.release()

    assets = tmp_path / "exports"
    (assets / "assets").mkdir(parents=True)
    index = []
    paths = ["agents/arms.vmdl", "weapons/knife.vmdl", "agents/other.vmdl"]
    for number, (name, size) in enumerate(zip(paths, (0.5, 0.9, 1.5))):
        arrays = [
            np.array([[-size, -size, 0], [size, -size, 0], [0, size, 0]], "f4") * 0.0254,
            np.zeros((3, 4), "u2"), np.tile([1., 0, 0, 0], (3, 1)).astype("f4"),
            np.arange(3, dtype="u4"), np.eye(4, dtype="f4").reshape(1, 16),
        ]
        raw = b"".join(array.tobytes() for array in arrays)
        (assets / "assets" / f"{number}.bin").write_bytes(raw)
        views, accessors, offset = [], [], 0
        for array, component, kind in zip(arrays, (5126, 5123, 5126, 5125, 5126), ("VEC3", "VEC4", "VEC4", "SCALAR", "MAT4")):
            views.append(dict(buffer=0, byteOffset=offset, byteLength=array.nbytes))
            accessors.append(dict(bufferView=len(views) - 1, componentType=component, type=kind, count=len(array)))
            offset += array.nbytes
        model = dict(buffers=[dict(uri=f"{number}.bin", byteLength=len(raw))], bufferViews=views, accessors=accessors,
                     nodes=[dict(name="root"), dict(name="part", mesh=0, skin=0)], skins=[dict(joints=[0], inverseBindMatrices=4)],
                     meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, JOINTS_0=1, WEIGHTS_0=2), indices=3)])])
        (assets / "assets" / f"{number}.gltf").write_text(json.dumps(model))
        index.append(dict(source_path=name, asset_file=f"{number}.gltf", bones=["root"], meshes=[dict(name="part", group_mask=1)]))
    (assets / "models.json").write_text(json.dumps(index))

    clip = tmp_path / "match/round=000/pov=00"
    clip.mkdir(parents=True)
    pq.write_table(pa.table({"player_slot": [10, 7], "pov_idx": [0, 1], "starting_side": ["T", "CT"]}), clip.parent.parent / "clips.parquet")
    (clip / "metadata.json").write_text(json.dumps(dict(width=64, height=64, fps=32, frames=2, frame0_tick=1000)))
    poses, cameras = [], []
    for frame in range(2):
        for model, z, first_person, slot in zip(paths, (0.3, 0.6, 0.8), (True, True, False), (10, 10, 7)):
            poses.append(dict(frame_idx=frame, capture_frame_id=100 + frame, player_slot=slot, model=model,
                              mesh_group_mask=1, viewmodel=first_person, draw_enabled=True,
                              bones=[dict(position=[0., 0., z], rotation=[0., 0., 0., 1.], scale=1.)]))
        # Disabled stale models must not be loaded or drawn.
        poses.append(dict(poses[-2], model="weapons/not_exported.vmdl", draw_enabled=False))
        for kind in ("pov", "viewmodel"):
            cameras.append(dict(frame_idx=frame, capture_frame_id=100 + frame, camera_kind=kind,
                                view_matrix=np.eye(4).ravel().tolist(), projection=np.eye(4).ravel().tolist()))
    pq.write_table(pa.Table.from_pylist(poses), clip / "poses.parquet", row_group_size=4)
    pq.write_table(pa.Table.from_pylist(cameras), clip / "cameras.parquet")

    mesh = tmp_path / "map.mesh"
    vertices = np.array([[-1, -1, 0.4], [0, -1, 0.4], [-1, 1, 0.4]], "<f4")
    mesh.write_bytes(b"AWMH" + struct.pack("<III", 1, 3, 1) + vertices.tobytes() + np.arange(3, dtype="<u4").tobytes())
    return clip, assets, mesh


def test_bone_units_rotation_and_selected_mesh_parts(captured_clip):
    _, assets, _ = captured_clip
    asset = json.loads((assets / "models.json").read_text())[0]
    assert len(load_model(assets, asset, 1)) == 1
    assert load_model(assets, asset, 2) == []
    matrix = bone_matrices([dict(position=[10, 20, 30], rotation=[0, 0, np.sqrt(0.5), np.sqrt(0.5)], scale=2)])[0]
    np.testing.assert_allclose(matrix @ [0.0254, 0, 0, 1], [10, 22, 30, 1], atol=1e-6)


def test_shared_depth_and_player_occlusion(captured_clip):
    clip, assets, mesh = captured_clip
    poses = pq.ParquetFile(clip / "poses.parquet").read_row_group(0).to_pandas()
    cameras = pq.ParquetFile(clip / "cameras.parquet").read().to_pandas()
    cameras = cameras[cameras.frame_idx.eq(0)].set_index("camera_kind")
    renderer = MaskRenderer(assets, 64, 64, mesh, {10: 0, 7: 1})
    try:
        labels = renderer.render_frame(poses, cameras)
        images = split_mask_labels(labels, {"label_map": mask_label_map({10: 0, 7: 1}, PLAYER_COLORS, DROPPED_WEAPON_COLOR)})
        assert np.any(images["other_players"] == 7)
        assert images["fp_viewmodel"].any()
        assert images["fp_viewmodel"][32, 32] == 1
        assert not np.any((images["other_players"] > 0) & images["fp_viewmodel"])
        assert images["other_players"][56, 4] == 0
        assert set(np.unique(labels)) == {0, 1, 3}
    finally:
        renderer.close()


def test_lossless_output_frames_and_selected_files(captured_clip):
    clip, assets, mesh = captured_clip
    output = render_masks(clip, assets, mesh)
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["frames"] == 2 and metadata["fps"] == 32
    assert set(metadata["masks"]) == {"masks"}
    assert {path.name for path in output.glob("*.mkv")} == {"masks.mkv"}
    assert not list(output.glob(".*.mkv"))
    with av.open(str(output / "masks.mkv")) as video:
        assert video.streams.video[0].codec_context.name == "ffv1"
        assert video.streams.video[0].average_rate == 32
        frames = [frame.to_ndarray(format="gray") for frame in video.decode(video=0)]
    assert len(frames) == 2 and frames[0].shape == (64, 64)
    assert set(np.unique(frames[0])) == {0, 1, 3}
    np.testing.assert_array_equal(frames[0], frames[1])
    decoded = split_mask_labels(frames[0], metadata)
    assert set(decoded) == {"fp_viewmodel", "weapons", "other_players"}
    assert metadata["player_colors"]["10"]["weapon_rgb"] == (PLAYER_COLORS[0] // 2).tolist()
    assert metadata["player_colors"]["7"]["player_rgb"] == [92, 221, 215]
    assert metadata["label_map"]["13"]["rgb"] == [46, 110, 107]


def test_bad_frame_binding_cleans_up(captured_clip):
    clip, assets, mesh = captured_clip
    path = clip / "cameras.parquet"
    cameras = pq.ParquetFile(path).read().to_pandas()
    cameras.loc[cameras.frame_idx.eq(1), "capture_frame_id"] = 999
    pq.write_table(pa.Table.from_pandas(cameras, preserve_index=False), path)
    with pytest.raises(ValueError, match="capture IDs differ"):
        render_masks(clip, assets, mesh)
    assert not list((clip / "annotations").glob("*.mkv"))
    assert not list((clip / "annotations").glob(".*.mkv"))


def test_world_masks_require_map_occlusion(tmp_path):
    with pytest.raises(ValueError, match="map_mesh"):
        render_masks(tmp_path, tmp_path, None)


def test_parallel_masks_match_serial_pixels_and_preserve_clip_order(captured_clip, tmp_path):
    clip, assets, mesh = captured_clip
    other = clip.parent / "pov=01"
    shutil.copytree(clip, other)
    clips = [other, clip]
    serial = [tmp_path / "serial" / path.name for path in clips]
    parallel = [tmp_path / "parallel" / path.name for path in clips]
    serial_status, parallel_status = [], []
    assert render_mask_clips(clips, assets, mesh, serial, workers=1, on_status=serial_status.append) == serial
    assert render_mask_clips(clips, assets, mesh, parallel, workers=2, on_status=parallel_status.append) == parallel
    assert serial_status == parallel_status == ["Masks 0/2 clips", "Masks 1/2 clips", "Masks 2/2 clips"]
    for before, after in zip(serial, parallel):
        with av.open(str(before / "masks.mkv")) as left, av.open(str(after / "masks.mkv")) as right:
            left_frames = [frame.to_ndarray(format="rgb24") for frame in left.decode(video=0)]
            right_frames = [frame.to_ndarray(format="rgb24") for frame in right.decode(video=0)]
        np.testing.assert_array_equal(left_frames, right_frames)
        assert json.loads((after / "metadata.json").read_text())["fps"] == 32


def test_parallel_mask_failure_does_not_publish_a_finished_video(captured_clip, tmp_path):
    clip, assets, mesh = captured_clip
    path = clip / "cameras.parquet"
    cameras = pq.ParquetFile(path).read().to_pandas()
    cameras.loc[cameras.frame_idx.eq(1), "capture_frame_id"] = 999
    pq.write_table(pa.Table.from_pandas(cameras, preserve_index=False), path)
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="capture IDs differ"):
        render_mask_clips([clip], assets, mesh, [output], workers=2)
    assert not list(output.glob("*.mkv"))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("player_slot", [7, 0])
def test_world_weapons_are_separate_from_hands_and_share_occlusion(captured_clip, player_slot):
    clip, assets, mesh = captured_clip
    poses = pq.ParquetFile(clip / "poses.parquet").read_row_group(0).to_pandas()
    cameras = pq.ParquetFile(clip / "cameras.parquet").read().to_pandas()
    cameras = cameras[cameras.frame_idx.eq(0)].set_index("camera_kind")
    weapon = poses.iloc[1].copy()
    weapon["viewmodel"], weapon["player_slot"] = False, player_slot
    weapon["bones"] = [dict(position=[0.8, 0.4, 0.5], rotation=[0., 0., 0., 1.], scale=1.)]
    renderer = MaskRenderer(assets, 64, 64, mesh, {10: 0, 7: 1})
    try:
        metadata = {"label_map": mask_label_map({10: 0, 7: 1}, PLAYER_COLORS, DROPPED_WEAPON_COLOR)}
        original = split_mask_labels(renderer.render_frame(poses, cameras), metadata)
        assert not original["weapons"].any()
        assert original["fp_viewmodel"].any()

        # A world weapon remains visible outside the first-person silhouette.
        with_weapon = pd.concat([poses, pd.DataFrame([weapon])], ignore_index=True)
        images = split_mask_labels(renderer.render_frame(with_weapon, cameras), metadata)
        world_pixels = images["weapons"].any(axis=2) & (images["fp_viewmodel"] == 0)
        assert world_pixels.any()
        assert not np.any(images["weapons"].any(axis=2) & images["fp_viewmodel"].astype(bool))
        expected_color = DROPPED_WEAPON_COLOR if player_slot == 0 else PLAYER_COLORS[1] // 2
        assert np.all(images["weapons"][world_pixels] == expected_color)
        assert not images["other_players"][world_pixels].any()
        regions = [images["fp_viewmodel"].astype(bool), images["weapons"].any(axis=2), images["other_players"] > 0]
        assert all(not np.any(left & right) for index, left in enumerate(regions) for right in regions[index + 1:])
        # A player's body hides a weapon behind it; disabling it also removes it.
        with_weapon.at[len(with_weapon) - 1, "bones"] = [dict(position=[0., 0., 0.9], rotation=[0., 0., 0., 1.], scale=1.)]
        behind = split_mask_labels(renderer.render_frame(with_weapon, cameras), metadata)
        np.testing.assert_array_equal(behind["weapons"], original["weapons"])

        # The map wall also hides world weapons, while nearer ones remain visible.
        with_weapon.at[len(with_weapon) - 1, "bones"] = [dict(position=[-0.8, -0.4, 0.5], rotation=[0., 0., 0., 1.], scale=1.)]
        behind_wall = split_mask_labels(renderer.render_frame(with_weapon, cameras), metadata)
        assert not behind_wall["weapons"][56, 4].any()
        with_weapon.at[len(with_weapon) - 1, "bones"] = [dict(position=[-0.8, -0.4, 0.3], rotation=[0., 0., 0., 1.], scale=1.)]
        in_front = split_mask_labels(renderer.render_frame(with_weapon, cameras), metadata)
        np.testing.assert_array_equal(in_front["weapons"][56, 4], expected_color)

        with_weapon.at[len(with_weapon) - 1, "draw_enabled"] = False
        hidden = split_mask_labels(renderer.render_frame(with_weapon, cameras), metadata)
        np.testing.assert_array_equal(hidden["weapons"], original["weapons"])
    finally:
        renderer.close()


def test_cli_discovers_clips_and_preserves_output_paths(captured_clip, tmp_path, monkeypatch):
    clip, assets, mesh = captured_clip
    inputs = tmp_path / "rendered"
    for pov in (0, 1):
        shutil.copytree(clip, inputs / f"round=001/pov={pov:02d}")
    script = Path(__file__).resolve().parents[2] / "scripts/annotations/generate_masks.py"
    spec = importlib.util.spec_from_file_location("render_masks_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    shutil.copyfile(clip.parent.parent / "clips.parquet", inputs / "clips.parquet")
    output = tmp_path / "masks"
    monkeypatch.setattr(sys, "argv", [str(script), "--input", str(inputs), "--assets", str(assets), "--map_mesh", str(mesh), "--output", str(output)])
    cli.main()
    for pov in (0, 1):
        saved = output / f"round=001/pov={pov:02d}"
        assert (saved / "masks.mkv").is_file()
        assert not (saved / "other_players.mkv").exists()


def test_dropped_weapon_color_without_a_first_person_model(captured_clip):
    clip, assets, mesh = captured_clip
    poses = pq.ParquetFile(clip / "poses.parquet").read_row_group(0).to_pandas()
    cameras = pq.ParquetFile(clip / "cameras.parquet").read().to_pandas()
    cameras = cameras[cameras.frame_idx.eq(0)].set_index("camera_kind")
    dropped = poses.iloc[[1]].copy()
    dropped["viewmodel"], dropped["player_slot"] = False, 0
    renderer = MaskRenderer(assets, 64, 64, mesh)
    try:
        labels = renderer.render_frame(dropped, cameras)
        images = split_mask_labels(labels, {"label_map": mask_label_map({}, PLAYER_COLORS, DROPPED_WEAPON_COLOR)})
        foreground = labels == 22
        assert foreground.any()
        assert np.all(images["weapons"][foreground] == DROPPED_WEAPON_COLOR)
        assert not images["fp_viewmodel"].any()
    finally:
        renderer.close()


def test_cli_uses_exported_build_assets_and_infers_map(captured_clip, tmp_path, monkeypatch):
    from dataset.annotations.assets import export as asset_module

    clip, assets, mesh = captured_clip
    build = dict(patch_version="1.41.9.0", source_revision="11106093")
    monkeypatch.setattr(asset_module, "DEFAULT_ASSETS", tmp_path / "cache")
    cached = asset_module.get_assets_path(build)
    shutil.copytree(assets, cached)
    (cached / "maps").mkdir()
    shutil.copyfile(mesh, cached / "maps/de_dust2.mesh")
    (clip.parent.parent / "metadata.json").write_text(json.dumps(dict(map="de_dust2", game_builds=[build])))

    script = Path(__file__).resolve().parents[2] / "scripts/annotations/generate_masks.py"
    spec = importlib.util.spec_from_file_location("default_mask_assets_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(sys, "argv", [str(script), "--input", str(clip), "--workers", "1"])
    cli.main()
    assert (clip / "annotations/masks.mkv").is_file()
    assert cached.name == "1.41.9.0-11106093"
    assert asset_module.get_assets_path(dict(build, source_revision="11106094")) != cached
