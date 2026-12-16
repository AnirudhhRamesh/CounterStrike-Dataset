"""Generate player boxes and visibility for verified frames."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from awpy import VisibilityChecker
from tqdm import tqdm

from dataset.utils import get_match_path
from dataset.annotations.masks.visibility import project_players, read_eye_offsets, smoke_intervals

VISIBILITY_SCHEMA = pa.schema([
    ("match_id", pa.string()), ("round_idx", pa.int32()), ("pov_idx", pa.int16()),
    ("frame_idx", pa.int64()), ("tick", pa.int64()), ("camera_known", pa.bool_()),
    ("players", pa.list_(pa.struct([
        ("player_id", pa.int16()), ("relation", pa.string()), ("bbox", pa.list_(pa.int32(), 4)),
        ("line_of_sight", pa.bool_()), ("smoke_possible", pa.bool_()), ("visible", pa.bool_()),
    ]))),
])


def generate_boxes(dataset, clips, demo_paths, config, *, map_mesh=None, on_status=None):
    """Save visibility tables and return the number of annotated frames."""
    dataset = Path(dataset)
    schema = VISIBILITY_SCHEMA.with_metadata({
        b"method": b"approximate_body_bounds_awpy_static_geometry_smoke_spheres",
        b"map_version": str(config["map_version"]).encode(),
    })
    checkers = {}
    frames = 0
    for (map_name, match_id), selected in clips.groupby(["map", "match_id"], sort=True):
        if on_status is not None:
            on_status(f"Boxes 0/{len(selected)} clips")

        relative = get_match_path(map_name, match_id)
        match = dataset / "clips" / relative
        states = pd.read_parquet(match / "states.parquet")
        offsets = read_eye_offsets(Path(demo_paths[match_id]))
        states = states.merge(offsets, on=["tick", "player_id"], how="left", validate="one_to_one")
        events = pd.read_parquet(match / "events.parquet")
        planned = pd.read_parquet(match / "clips.parquet")
        metadata = json.loads((match / "metadata.json").read_text())

        if map_name not in checkers:
            checkers[map_name] = VisibilityChecker(map_mesh) if map_mesh is not None else VisibilityChecker(map_name, version=config["map_version"])

        video = metadata["render_config"]["video"]
        rows = _box_rows(selected, states, events, planned, checkers[map_name], metadata["fov_lookup"], video, config, on_status=on_status)
        if on_status is not None:
            on_status("Writing box annotations")
        write_visibility(dataset / "annotations" / relative / "visibility.parquet", pa.Table.from_pylist(rows, schema=schema))
        frames += len(rows)
    return frames


def write_visibility(path, table):
    """Finish writing the new table before replacing the old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".parquet.tmp")
    try:
        pq.write_table(table, temporary, compression="zstd")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _box_rows(clips, states, events, planned, checker, fov, video, config, *, on_status=None):
    """Use captured first ticks and decoded lengths to annotate the saved frames."""
    fps = int(clips.fps.iloc[0])
    sample_hz = config["sample_hz"]
    if sample_hz <= 0 or fps % sample_hz:
        raise ValueError("Annotation sample_hz must divide the captured frame rate")

    if states.duplicated(["tick", "player_id"]).any():
        raise ValueError("Duplicate player state ticks")

    frames = {}
    for clip in clips.itertuples():
        for index in range(0, clip.num_frames, fps // sample_hz):
            frames.setdefault(clip.frame0_tick + index * clip.frame_tick_stride, None)
    # Reuse each tick's player positions across all ten views.
    by_tick = {}
    for player in states[states.tick.isin(frames)].itertuples(index=False):
        by_tick.setdefault(player.tick, {})[player.player_id] = player
    live_by_tick = {}
    fields = ["pos_x", "pos_y", "pos_z", "pitch", "yaw", "duck_amount", "active_weapon_id", "zoom_level"]
    for tick, frame in by_tick.items():
        live = [player for player in frame.values() if player.player_alive and player.team_num in (2, 3)]
        if not np.isfinite([[getattr(player, field) for field in fields] for player in live]).all():
            raise ValueError(f"Missing live-player camera or position at tick {tick}")
        live_by_tick[tick] = live

    smokes = smoke_intervals(events, planned)
    rows = []
    progress = tqdm(clips.itertuples(), total=len(clips), desc=str(clips.match_id.iloc[0]), unit="clip", leave=None, disable=on_status is not None)
    for count, clip in enumerate(progress, start=1):
        for index in range(0, clip.num_frames, fps // sample_hz):
            tick = clip.frame0_tick + index * clip.frame_tick_stride
            frame = by_tick.get(tick)
            if frame is None or clip.player_id not in frame:
                raise ValueError(f"Missing player state at tick {tick}")

            observer = frame[clip.player_id]
            live = live_by_tick[tick]

            # Keep the view unknown after death or when its recorded camera offset is missing.
            offsets = np.array([observer.eye_offset_x, observer.eye_offset_y, observer.eye_offset_z], dtype=float)
            known = bool(observer.player_alive) and bool(np.isfinite(offsets).all())
            active_smokes = [smoke for smoke in smokes if smoke["start_tick"] <= tick <= smoke["end_tick"]]
            players = project_players(observer, live, checker, fov, video["width"], video["height"], active_smokes, config) if known else None
            rows.append(dict(match_id=clip.match_id, round_idx=clip.round_idx, pov_idx=clip.pov_idx,
                             frame_idx=index, tick=tick, camera_known=known, players=players))
        if on_status is not None:
            on_status(f"Boxes {count}/{len(clips)} clips")
    return rows
