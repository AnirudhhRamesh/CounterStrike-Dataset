"""Combine completed match metadata and identify files for publication."""

import json
from pathlib import Path

import pandas as pd

from dataset.postprocessing.normalization import merge_normalization_stats
from dataset.utils import get_match_path, write_json


def save_match_metadata(dataset_path, map_name, match_id, shard_index):
    """Keep each completed match's metadata separate so workers can finish independently."""
    dataset = Path(dataset_path)
    target = dataset / "match-results" / get_match_path(map_name, match_id)
    target.mkdir(parents=True, exist_ok=True)
    (target / "complete.json").unlink(missing_ok=True)
    sources = {name: dataset / "metadata" / f"{name}.parquet" for name in ("matches", "rounds", "clips")}
    sources["shards"] = Path(shard_index)
    for name, source in sources.items():
        if source.exists():
            table = pd.read_parquet(source)
            table[table.match_id.eq(match_id)].to_parquet(target / f"{name}.parquet", index=False)
    statistics = dataset / "indexes/normalization" / f"{match_id}.json"
    if statistics.exists():
        (target / "normalization.json").write_bytes(statistics.read_bytes())
    write_json(target / "complete.json", dict(map=map_name, match_id=match_id))
    return target


def finalize_dataset(match_results, output):
    """Combine completed match metadata with one writer, locally or after cloud uploads."""
    output = Path(output)
    matches = sorted(path.parent for path in Path(match_results).glob("map=*/match=*/complete.json"))
    if not matches:
        return []

    paths = []
    for name in ("matches", "rounds", "clips", "shards"):
        tables = [pd.read_parquet(match / f"{name}.parquet") for match in matches if (match / f"{name}.parquet").exists()]
        if not tables:
            continue
        table = pd.concat(tables, ignore_index=True)
        keys = ["file"] if name == "shards" else [key for key in ("match_id", "round_id", "pov_id") if key in table]
        if table.duplicated(keys).any():
            raise ValueError(f"Duplicate {name} entries in completed match metadata")
        path = output / ("indexes" if name == "shards" else "metadata") / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.parquet")
        table.sort_values(keys).to_parquet(temporary, index=False, compression="zstd")
        temporary.replace(path)
        paths.append(path)

    # Training statistics can be merged once the release's training matches have been chosen.
    train = output / "splits/train.parquet"
    if train.exists():
        ids = set(pd.read_parquet(train).match_id)
        reports = [json.loads((match / "normalization.json").read_text()) for match in matches
                   if match.name.removeprefix("match=") in ids and (match / "normalization.json").exists()]
        if reports:
            path = output / "normalization_stats.json"
            temporary = path.with_suffix(".tmp.json")
            temporary.write_text(json.dumps(merge_normalization_stats(reports), indent=2) + "\n")
            temporary.replace(path)
            paths.append(path)
    return paths


def validate_release_folder(directory):
    """Check that indexed shards exist and private pipeline folders stay out of the release."""
    directory = Path(directory)
    for path in directory.rglob("*"):
        relative = path.relative_to(directory)
        parts = relative.parts
        private = (
            parts[0] in ("work", "clips", "match-results", "map-geometry", "processing", "completed")
            or parts[:2] == ("indexes", "normalization")
            or (parts[0] == "annotations" and parts[3:4] == ("assets",))
        )
        if path.is_symlink() or private:
            raise ValueError(f"Unexpected file in release folder: {relative}")

    index_path = directory / "indexes/shards.parquet"
    if not index_path.is_file():
        raise ValueError("Release folder is missing indexes/shards.parquet")

    index = pd.read_parquet(index_path)
    if index.empty or index["file"].isna().any():
        raise ValueError("Release shard index must list a base shard for each entry")

    for column in ("file", "depth_file", "masks_file"):
        if column not in index:
            continue
        for name in index[column].dropna().unique():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or path.suffix != ".tar" or not (directory / path).is_file():
                raise ValueError(f"Missing or invalid release shard: {name}")
