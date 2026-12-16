"""Compute normalization statistics from training WebDataset shards."""

import argparse
import json
from pathlib import Path

from dataset.postprocessing.normalization import compute_normalization_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Release dataset root, shard directory or .tar file")
    parser.add_argument("--split", type=Path, required=True, help="Training match split, e.g. train.parquet")
    parser.add_argument("--output", type=Path, help="Output directory; defaults to <dataset>/metadata")

    args = parser.parse_args()

    if args.output is None:
        args.output = (args.dataset.parent if args.dataset.is_file() else args.dataset) / "metadata"

    result = compute_normalization_stats(root=args.dataset, split=args.split)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "normalization_stats.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
