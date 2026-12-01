"""Keep private captures out of the public dataset while retaining gameplay tables."""

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dataset.annotations.masks.boxes import VISIBILITY_SCHEMA, write_visibility
from dataset.release import save_match_metadata
from dataset.postprocessing.tables import write_release_labels
from pipeline import DatasetPipeline


def test_public_layout_keeps_combined_visibility_and_excludes_private_files(tmp_path):
    pipeline = DatasetPipeline(tmp_path)
    source, output = pipeline.work / "dataset", pipeline.dataset
    match = "map=de_dust2/match=0123456789"
    capture = source / "clips" / match
    capture.mkdir(parents=True)
    for name in ("actions", "states", "events"):
        rows = dict(round_idx=[0, 1], tick=[100, 200])
        if name == "states":
            rows["last_place_name"] = ["BombsiteA", "Middle"]
        pd.DataFrame(rows).to_parquet(capture / f"{name}.parquet", index=False)
    (capture / "raw.mp4").write_bytes(b"private capture")
    (capture / "verification.json").write_text(json.dumps({"private": "QA diagnostics"}))
    write_release_labels(source, output, "de_dust2", "0123456789", [0])
    states = pd.read_parquet(output / "labels" / match / "states.parquet")
    assert states.round_idx.tolist() == [0]
    assert states.last_place_name.tolist() == ["BombsiteA"]

    row = dict(match_id="0123456789", round_idx=0, pov_idx=0, frame_idx=0, tick=100, camera_known=True,
               players=[dict(player_id=1, relation="enemy", bbox=[1, 2, 30, 40], line_of_sight=True, smoke_possible=False, visible=True)])
    table = pa.Table.from_pylist([row], schema=VISIBILITY_SCHEMA)
    write_visibility(output / "annotations" / match / "visibility.parquet", table)
    (source / "annotations" / match / "assets").mkdir(parents=True)
    (source / "annotations" / match / "assets/private.json").write_text("private asset")
    (source / "metadata").mkdir()
    for name in ("matches", "rounds", "clips"):
        pd.DataFrame({"match_id": ["0123456789"]}).to_parquet(source / "metadata" / f"{name}.parquet", index=False)
    shard = output / "shards" / match / "000000.tar"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"verified archive fixture")
    (source / "indexes/normalization").mkdir(parents=True)
    (source / "indexes/normalization/0123456789.json").write_text("private statistics")
    (output / "indexes").mkdir()
    pd.DataFrame([dict(match_id="0123456789", map="de_dust2", file=shard.relative_to(output).as_posix())]).to_parquet(output / "indexes/shards.parquet", index=False)

    subset = output / "releases" / "small"
    subset.mkdir(parents=True)
    pd.DataFrame({"match_id": ["0123456789"]}).to_parquet(subset / "train.parquet", index=False)

    save_match_metadata(source, "de_dust2", "0123456789", output / "indexes/shards.parquet")
    pipeline.run(stage="finalize")
    manifest = json.loads((output / "release.json").read_text())
    assert {entry["path"] for entry in manifest["files"]} == {
        "metadata/matches.parquet", "metadata/rounds.parquet", "metadata/clips.parquet", "indexes/shards.parquet",
    }
    assert (source / "match-results" / match / "complete.json").is_file()
    assert not (output / "clips").exists()
    assert not list(output.rglob("verification.json"))
    assert (capture / "verification.json").is_file()
    assert not (output / "indexes/normalization").exists()
    assert not list(output.rglob("bboxes.parquet"))
    assert not list(output.rglob("private.json"))
    assert not list(output.rglob("*.tmp"))
    visible = pq.read_table(output / "annotations" / match / "visibility.parquet", partitioning=None).to_pylist()
    assert visible[0]["players"][0]["bbox"] == [1, 2, 30, 40]
    assert visible[0]["players"][0]["visible"] is True
    assert (capture / "raw.mp4").read_bytes() == b"private capture"

    shard.unlink()
    with pytest.raises(ValueError, match="Missing or invalid release shard"):
        pipeline.run(stage="finalize")
    assert not (output / "release.json").exists()
