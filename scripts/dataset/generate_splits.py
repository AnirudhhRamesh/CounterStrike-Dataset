#!/usr/bin/env python3
"""Generate train, validation and test tables from a final release manifest."""

import argparse
from pathlib import Path

from dataset.splits import DEFAULT_CONFIG, generate_splits


def main():
    """Assign matches to training, validation and test sets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest_path", type=Path, required=True, help="Downloaded final matches.parquet")
    parser.add_argument("--output", type=Path, help="Output directory; defaults to the dataset splits/ beside metadata/")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Split percentages and seed")

    args = parser.parse_args()
    train, val, test = generate_splits(args.manifest_path, config=args.config)

    dataset_path = args.manifest_path.parent
    if dataset_path.name == "metadata":
        dataset_path = dataset_path.parent

    output = args.output or dataset_path / "splits"
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("train", train), ("val", val), ("test", test)):
        path = output / f"{name}.parquet"
        temporary = path.with_suffix(".tmp.parquet")
        table.to_parquet(temporary, index=False)
        temporary.replace(path)

    print(f"Saved splits: {len(train):,} training, {len(val):,} validation and {len(test):,} test matches → {output}")


if __name__ == "__main__":
    main()
