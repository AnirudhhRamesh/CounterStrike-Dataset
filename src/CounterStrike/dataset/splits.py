"""Split whole matches into training, validation and test sets."""

import math
from pathlib import Path

import pandas as pd
import yaml

DEFAULT_CONFIG = Path("configs/dataset/splits.yaml")
SPLIT_NAMES = ("train", "val", "test")


def load_config(config_path=DEFAULT_CONFIG):
    """Read the split percentages and random seed."""
    settings = yaml.safe_load(Path(config_path).read_text())
    config = settings.get("splits") if isinstance(settings, dict) else None
    if not isinstance(config, dict) or set(config) != {"train", "val", "test", "seed"}:
        raise ValueError("Split config must contain train, val, test and seed under splits")

    ratios = [config[name] for name in SPLIT_NAMES]
    if any(type(ratio) not in (int, float) or not math.isfinite(ratio) or not 0 <= ratio <= 1 for ratio in ratios):
        raise ValueError("Split percentages must be numbers between 0 and 1")

    if not math.isclose(sum(ratios), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Split percentages must sum to 1")

    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("Split seed must be a nonnegative integer")

    return config


def generate_splits(manifest_path, config=DEFAULT_CONFIG):
    """Return the train, validation and test match tables."""
    manifest_path = Path(manifest_path)
    config = load_config(config)
    matches = pd.read_parquet(manifest_path)
    if "match_id" not in matches or matches.match_id.isna().any() or not matches.match_id.is_unique:
        raise ValueError("Manifest must contain unique, non-null match_id values")

    # Sort before shuffling so input row order does not change the split.
    matches = matches.sort_values("match_id").sample(frac=1, random_state=config["seed"]).reset_index(drop=True)
    train_end = int(len(matches) * config["train"])
    val_end = int(len(matches) * (config["train"] + config["val"]))
    names = ["train"] * train_end + ["val"] * (val_end - train_end) + ["test"] * (len(matches) - val_end)
    matches["split"] = pd.Series(names, dtype="string")
    matches = matches.sort_values("match_id").reset_index(drop=True)

    train = matches.loc[matches.split.eq("train")].reset_index(drop=True)
    val = matches.loc[matches.split.eq("val")].reset_index(drop=True)
    test = matches.loc[matches.split.eq("test")].reset_index(drop=True)
    return train, val, test


def read_release_matches(directory, split=None):
    """Read a finalized release's match assignments."""
    if split is not None and split not in ("train", "val", "test"):
        raise ValueError("split must be train, val or test")

    directory = Path(directory)
    tables = []
    for name in ("train", "val", "test"):
        table = pd.read_parquet(directory / f"{name}.parquet", columns=["match_id"])
        if table.match_id.isna().any() or table.match_id.duplicated().any():
            raise ValueError(f"Invalid or duplicate match IDs in {name} split")
        tables.append(table.assign(split=name))
    membership = pd.concat(tables, ignore_index=True)
    if membership.match_id.duplicated().any():
        raise ValueError("A release match cannot belong to multiple splits")

    path = directory / "matches.parquet"
    if path.is_file():
        matches = pd.read_parquet(path, columns=["match_id", "split"])
        if matches.match_id.isna().any() or not matches.match_id.is_unique:
            raise ValueError("Invalid or duplicate match IDs in release membership")
        if set(matches.itertuples(index=False, name=None)) != set(membership.itertuples(index=False, name=None)):
            raise ValueError("Release membership differs from the published split assignments")

    return membership if split is None else membership[membership.split.eq(split)].copy()
