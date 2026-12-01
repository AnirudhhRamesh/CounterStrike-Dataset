"""Check camera travel against the movement inputs packed for each video frame."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from dataset.labels.actions_states import ACTIONS_DTYPE
from dataset.postprocessing.verification.media import check_clip, movement_without_input
from renderer.poses import CAMERA_SCHEMA


def moving_clip(tmp_path, frames=65, speed=250):
    path = tmp_path / "cameras.parquet"
    rows = []
    for i in reversed(range(frames)):
        # Turn the camera around a point far from the world origin as the player moves.
        angle = i / 10
        c, s = np.cos(angle), np.sin(angle)
        view = np.eye(4)
        view[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        view[:3, 3] = -view[:3, :3] @ [1000 + i * speed / 32, 500, 64 + i]
        for kind in ("pov", "viewmodel"):
            matrix = view if kind == "pov" else np.eye(4)
            rows.append(dict(frame_idx=i, camera_kind=kind, view_matrix=matrix.ravel(), projection=np.eye(4).ravel()))
    pq.write_table(pa.Table.from_pylist(rows, schema=CAMERA_SCHEMA), path)
    actions = np.zeros(frames, dtype=ACTIONS_DTYPE)
    actions["tick"] = 101 + 2 * np.arange(frames)
    states = pd.DataFrame(dict(tick=np.arange(101, int(actions["tick"][-1]) + 1), player_alive=True, grounded=True))
    return path, actions, states


def test_two_seconds_of_travel_without_directional_input(tmp_path):
    path, actions, states = moving_clip(tmp_path)
    actions["buttons"] = 1 << 4  # Jump recorded, with no directional key.
    assert movement_without_input(path, actions, states, 32) == [[0, 64]]
    for direction in range(4):
        actions["buttons"][30] = 1 << direction
        assert movement_without_input(path, actions, states, 32) == []


@pytest.mark.parametrize(("frames", "speed"), [(64, 250), (1, 250), (65, 0), (65, 50), (65, 600)])
def test_short_or_out_of_speed_range(tmp_path, frames, speed):
    path, actions, states = moving_clip(tmp_path, frames, speed)
    assert movement_without_input(path, actions, states, 32) == []


@pytest.mark.parametrize(("name", "value", "tick"), [("player_alive", False, 229), ("grounded", False, 101), ("grounded", None, 160)])
def test_every_tick_must_be_alive_and_grounded(tmp_path, name, value, tick):
    path, actions, states = moving_clip(tmp_path)
    states[name] = states[name].astype("boolean")
    states.loc[states.tick == tick, name] = value
    assert movement_without_input(path, actions, states, 32) == []


def test_missing_pov_camera_cannot_be_treated_as_no_travel(tmp_path):
    path, actions, states = moving_clip(tmp_path)
    data = pq.read_table(path)
    pq.write_table(data.slice(1), path)
    with pytest.raises(ValueError, match="one POV camera per captured frame"):
        movement_without_input(path, actions, states, 32)


@pytest.mark.parametrize("capture_poses", [True, False])
def test_missing_camera_is_required_only_for_pose_capture(tmp_path, capture_poses):
    config = yaml.safe_load(Path("configs/dataset/verification_config.yaml").read_text())
    meta = dict(match_id="test", round_idx=0, pov_idx=0, sample_key="test", frames=65, frame0_tick=101,
                render_config=dict(capture_poses=capture_poses))
    result, _ = check_clip(tmp_path, meta, config, labels="Missing test labels")
    assert ("cameras.parquet" in result["missing_files"]) == capture_poses
    assert result["movement_without_input_intervals"] is None
