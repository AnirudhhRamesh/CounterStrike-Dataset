"""Add player visibility and bounding boxes to a dataset."""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from dataset.annotations.annotate_dataset import DEFAULT_CONFIG
from dataset.annotations.masks.boxes import generate_boxes


def main():
    """Annotate verified frames and save the tables under annotations/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", type=Path, required=True, help="Dataset root containing metadata/clips.parquet")
    parser.add_argument("--manifest_path", type=Path, required=True, help="Processed manifest containing the local demo paths")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Annotation settings")

    args = parser.parse_args()

    clips = pd.read_parquet(args.dataset_path / "metadata/clips.parquet")
    demos = pd.read_parquet(args.manifest_path).set_index("match_id").demo_path
    config = yaml.safe_load(args.config.read_text())
    frames = generate_boxes(args.dataset_path, clips, demos, config)
    print(f"Annotated {frames:,} frames. Saved annotations to {args.dataset_path / 'annotations'}.")


if __name__ == "__main__":
    main()
