"""Save accepted labels and combine recorded poses and cameras into match tables."""

from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from renderer.poses import POSE_PARQUET_OPTIONS
from dataset.utils import get_match_path


def write_release_labels(dataset_path, output, map_name, match_id, rounds, include_poses=False):
    """Save the accepted rounds' action, state and event tables outside private clips."""
    dataset = Path(dataset_path)
    match = get_match_path(map_name, match_id)
    source = dataset / "clips" / match
    target = Path(output) / "labels" / match
    target.mkdir(parents=True, exist_ok=True)
    for name in ("actions", "states", "events"):
        table = pq.read_table(source / f"{name}.parquet", partitioning=None, filters=[("round_idx", "in", sorted(set(rounds)))])
        path = target / f"{name}.parquet"
        temporary = path.with_suffix(".parquet.tmp")
        try:
            pq.write_table(table, temporary, compression="zstd")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if include_poses:
        write_release_pose_tables(dataset, output, map_name, match_id)
    return target


def write_release_pose_tables(dataset_path, output, map_name, match_id):
    """Combine accepted clips' cameras and poses into frame-aligned match tables."""
    dataset = Path(dataset_path)
    match = get_match_path(map_name, match_id)
    clips = pq.read_table(dataset / "metadata/clips.parquet", filters=[("match_id", "=", match_id)], partitioning=None).to_pylist()
    if not clips:
        raise ValueError("Cannot publish camera/pose tables without verified clips")
    target = Path(output) / "labels" / match
    target.mkdir(parents=True, exist_ok=True)
    temporary = {name: target / f".{name}.parquet.tmp" for name in ("cameras", "poses")}
    writers = {}
    try:
        for clip in clips:
            directory = dataset / "clips" / match / f"round={clip['round_idx']:03d}" / f"pov={clip['pov_idx']:02d}"
            frames = int(clip["num_frames"])
            for name in ("cameras", "poses"):
                source = pq.ParquetFile(directory / f"{name}.parquet")
                prefix = pa.schema([("sample_key", pa.string()), ("match_id", pa.string()), ("round_idx", pa.int32()), ("pov_idx", pa.int16()), ("tick", pa.int64())])
                schema = pa.schema([*prefix, *source.schema_arrow], metadata=source.schema_arrow.metadata)
                if name not in writers:
                    options = POSE_PARQUET_OPTIONS if name == "poses" else dict(compression="zstd")
                    writers[name] = pq.ParquetWriter(temporary[name], schema, **options)
                elif not writers[name].schema.equals(schema, check_metadata=True):
                    raise ValueError(f"Inconsistent {name} schema across clips")
                camera_frames = set()
                for group in range(source.num_row_groups):
                    table = source.read_row_group(group)
                    indices = table["frame_idx"]
                    if table.num_rows and (pc.min(indices).as_py() < 0 or pc.max(indices).as_py() >= frames):
                        raise ValueError(f"{name} frame index outside verified clip")
                    if name == "cameras":
                        camera_frames.update(indices.to_pylist())
                    values = [clip["sample_key"], match_id, clip["round_idx"], clip["pov_idx"]]
                    columns = [pa.array([value] * table.num_rows, type=field.type) for value, field in zip(values, prefix)]
                    tick = pc.add(pc.multiply(pc.cast(indices, pa.int64()), int(clip["frame_tick_stride"])), int(clip["frame0_tick"]))
                    combined = pa.Table.from_arrays([*columns, tick, *table.columns], schema=schema)
                    writers[name].write_table(combined)
                if name == "cameras" and camera_frames != set(range(frames)):
                    raise ValueError("Cameras do not cover every verified video frame")
        for writer in writers.values():
            writer.close()
        writers.clear()
        for name, path in temporary.items():
            path.replace(target / f"{name}.parquet")
    finally:
        for writer in writers.values():
            writer.close()
        for path in temporary.values():
            path.unlink(missing_ok=True)
