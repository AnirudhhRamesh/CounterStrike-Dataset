"""Build dataset paths, calculate capture timing and read or write match tables."""

import hashlib
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from dataset.labels.actions_states import ACTIONS_SCHEMA, STATE_SCHEMA


def discover_demos(path):
    """Find demos from a single file or a local directory."""
    path = Path(path)
    if path.is_file() and path.suffix == ".dem":
        return [path]

    if not path.is_dir():
        raise ValueError("Provide a local .dem file or demos folder")

    directory = path

    demos = sorted(directory.rglob("*.dem"))
    if not demos:
        raise ValueError(f"No .dem files found in {directory}")
    return demos


def write_json(path, value):
    """Replace a JSON file after its new contents have been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def active_capture_seconds(intervals):
    """Count overlapping capture intervals once when measuring active FPS."""
    total, end = 0.0, None
    for start, stop in sorted(intervals):
        if stop <= start:
            raise ValueError("Capture interval must end after it starts")
        total += stop - start if end is None else max(0, stop - max(start, end))
        end = stop if end is None else max(end, stop)
    return total


def ticks_per_frame(fps):
    """Get the number of 64-Hz demo ticks covered by each video frame."""
    if type(fps) is not int or fps < 1 or fps > 64 or 64 % fps:
        raise ValueError("video.fps must be a positive integer that divides 64 (for example 16, 32 or 64)")
    return 64 // fps


def seconds_to_ticks(seconds, tick_rate=64):
    """Convert seconds to the nearest demo tick."""
    return round(seconds * tick_rate)


def get_capture_end_tick(clip, fps=32):
    """Fit whole video frames inside the processed clip's tick interval."""
    stride = ticks_per_frame(fps)
    start = int(clip["start_tick"])
    end = min(int(clip["end_tick"]), int(clip["round_end_tick"]))
    return start + (end - start) // stride * stride


def get_match_path(map_name, match_id):
    """Get the map and match directory inside clips or annotations."""
    return Path(f"map={map_name}/match={match_id}")


def get_clip_path(round_idx, pov_idx):
    """Get the round and player directory relative to its match directory."""
    return Path(f"round={round_idx:03d}/pov={pov_idx:02d}")


def sha256(path):
    """Return the SHA256 hash of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generate_match_id(demo_sha256):
    """Use the first ten characters of the demo hash as its match ID."""
    if not isinstance(demo_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", demo_sha256):
        raise ValueError("demo_sha256 must be 64 lowercase hexadecimal characters")

    return demo_sha256[:10]


# == Table functions ==

CLIP_PLAN_METADATA_KEY = b"cs2.clip_plan"
TABLE_FILES = ("actions.parquet", "states.parquet", "events.parquet", "clips.parquet")

PREPARED_FILES = (*TABLE_FILES, "label_qa.json")


def read_match_table(match_path, name, *, columns=None, filters=None):
    """Read the requested match table, optionally selecting columns and rows."""
    if name not in ("actions", "state", "events", "clips"):
        raise ValueError(f"Unknown match table: {name}")

    match_path = Path(match_path)
    filename = f"{name}.parquet"
    if name == "state":
        filename = "states.parquet"

    # Directory names identify matches but must not add columns to the saved schema.
    return pq.read_table(
        match_path / filename,
        columns=columns,
        filters=filters,
        partitioning=None,
    ).to_pandas()


def write_clip_plan(path, clips, metadata, qa):
    """Save the clip table with its match details and check results."""
    path = Path(path)
    embedded = dict(metadata, label_qa=qa, files={
        name: metadata["files"][name]
        for name in ("actions.parquet", "states.parquet", "events.parquet")
    })
    # The renderer reads these columns directly, without a separate metadata loader.
    clips = clips.assign(
        match_id=metadata["match_id"], demo_sha256=metadata["demo_sha256"], map=metadata["map"],
    )
    clips = clips.assign(duration_seconds=(clips.end_tick - clips.start_tick) / 64)
    table = pa.Table.from_pandas(clips, preserve_index=False)
    table = table.replace_schema_metadata({
        **(table.schema.metadata or {}), CLIP_PLAN_METADATA_KEY: json.dumps(embedded).encode()
    })
    pq.write_table(table, path, compression="zstd")


def validate_prepared_match(path, *, demo_sha256=None):
    """Check that prepared tables still match their saved file hashes."""
    path = Path(path)
    metadata = json.loads((path / "preparation.json").read_text())
    stored_demo_sha256 = metadata["demo_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", stored_demo_sha256) or metadata["match_id"] != stored_demo_sha256[:10]:
        raise ValueError("Invalid prepared match identity")

    if not re.fullmatch(r"[A-Za-z0-9_-]+", metadata["map"]):
        raise ValueError("Unsafe prepared map name")

    if metadata["tick_rate"] != 64:
        raise ValueError("Prepared tables must use 64 demo ticks per second")

    if demo_sha256 is not None and metadata["demo_sha256"] != demo_sha256:
        raise ValueError("Prepared tables belong to a different demo")

    for name in PREPARED_FILES:
        if sha256(path / name) != metadata["files"][name]:
            raise ValueError(f"Prepared table checksum mismatch: {name}")

    qa = json.loads((path / "label_qa.json").read_text())
    clips = read_match_table(path, "clips")
    keys = [f"r{row.round_idx:03d}_p{row.pov_idx:02d}" for row in clips.itertuples()]
    if keys != qa["accepted"] or metadata["total_clips"] != len(keys):
        raise ValueError("Prepared clip selection differs from label QA")

    rejected_count = len(qa["rejected"])
    if metadata["excluded_clips"] != rejected_count:
        raise ValueError("Prepared excluded count differs from label QA")

    if metadata["planned_clips"] != len(keys) + rejected_count:
        raise ValueError("Prepared clip counts differ from label QA")

    embedded = json.loads((pq.read_schema(path / "clips.parquet").metadata or {}).get(CLIP_PLAN_METADATA_KEY, b"{}"))
    expected = dict(metadata, label_qa=qa, files={
        name: metadata["files"][name]
        for name in ("actions.parquet", "states.parquet", "events.parquet")
    })
    if embedded != expected:
        raise ValueError("Embedded clip plan differs from prepared identity/policy/QA")

    return metadata


def write_tables(output_path, actions_table, states_table, events_table):
    """Save actions, states and events as match-level Parquet files."""
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Store each player's rows for a round together so readers can load just that part.
    groups = actions_table.groupby(["player_id", "round_idx"], dropna=False, sort=False).indices
    for name, dataframe, schema in zip(("actions", "states"), (actions_table, states_table), (ACTIONS_SCHEMA, STATE_SCHEMA)):
        table = pa.Table.from_pandas(dataframe, schema=schema, preserve_index=False)

        with pq.ParquetWriter(output_path / f"{name}.parquet", table.schema, compression="zstd") as writer:
            for indices in groups.values():
                writer.write_table(table.take(indices))
    events_table.to_parquet(output_path / "events.parquet", index=False, compression="zstd")
