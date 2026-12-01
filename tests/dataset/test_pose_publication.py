"""Preserve clip identity and recorded frames when publishing cameras and poses."""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dataset.postprocessing.tables import write_release_pose_tables
from renderer.poses import CAMERA_SCHEMA, POSE_SCHEMA


def test_camera_pose_tables_preserve_clips_and_frame_alignment(tmp_path):
    match_id = "0123456789"
    match = "map=de_dust2/match=" + match_id
    clips = []
    for pov in (0, 1):
        key = f"match_{match_id}__r000_p{pov:02d}"
        clips.append(dict(sample_key=key, match_id=match_id, round_idx=0, pov_idx=pov, num_frames=2, frame0_tick=100 + 100 * pov, frame_tick_stride=2))
        directory = tmp_path / "clips" / match / "round=000" / f"pov={pov:02d}"
        directory.mkdir(parents=True)
        cameras = [dict(frame_idx=i, capture_frame_id=1000 + i, camera_kind=kind, view_matrix=list(range(16)), projection=list(range(16))) for i in (0, 1) for kind in ("pov", "viewmodel")]
        poses = [dict(frame_idx=i, capture_frame_id=1000 + i, player_slot=7, model="agents/test.vmdl", bones=[dict(position=[1., 2., 3.], rotation=[0., 0., 0., 1.], scale=1.)]) for i in (0, 1)]
        pq.write_table(pa.Table.from_pylist(cameras, schema=CAMERA_SCHEMA), directory / "cameras.parquet")
        pq.write_table(pa.Table.from_pylist(poses, schema=POSE_SCHEMA), directory / "poses.parquet")
    (tmp_path / "metadata").mkdir()
    pd.DataFrame(clips).to_parquet(tmp_path / "metadata/clips.parquet", index=False)
    output = tmp_path / "release"
    write_release_pose_tables(tmp_path, output, "de_dust2", match_id)
    labels = output / "labels" / match
    cameras = pq.read_table(labels / "cameras.parquet", partitioning=None).to_pandas()
    poses = pq.read_table(labels / "poses.parquet", partitioning=None).to_pandas()
    assert len(cameras) == 8 and len(poses) == 4
    assert set(cameras.sample_key) == {clip["sample_key"] for clip in clips}
    assert cameras.groupby("pov_idx").tick.apply(list).to_dict() == {0: [100, 100, 102, 102], 1: [200, 200, 202, 202]}
    assert poses.groupby("pov_idx").tick.apply(list).to_dict() == {0: [100, 102], 1: [200, 202]}
    assert poses.iloc[0].bones[0]["position"].tolist() == [1., 2., 3.]
    assert cameras.iloc[0].view_matrix.tolist() == list(range(16))
    pose_file = pq.ParquetFile(labels / "poses.parquet")
    for index in range(pose_file.metadata.num_columns):
        column = pose_file.metadata.row_group(0).column(index)
        assert column.compression == "ZSTD"
        if column.physical_type == "FLOAT":
            assert "BYTE_STREAM_SPLIT" in column.encodings
            assert "RLE_DICTIONARY" not in column.encodings
    assert not list(labels.glob("*.tmp"))
    write_release_pose_tables(tmp_path, output, "de_dust2", match_id)
    assert pq.read_table(labels / "poses.parquet", partitioning=None).num_rows == 4

    bad = tmp_path / "clips" / match / "round=000/pov=01/cameras.parquet"
    table = pq.read_table(bad, partitioning=None)
    pq.write_table(table.filter(pa.compute.equal(table["frame_idx"], 0)), bad)
    with pytest.raises(ValueError, match="every verified video frame"):
        write_release_pose_tables(tmp_path, output, "de_dust2", match_id)
    assert pq.read_table(labels / "poses.parquet", partitioning=None).num_rows == 4
    assert not list(labels.glob("*.tmp"))
