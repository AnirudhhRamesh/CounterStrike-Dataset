"""Generate one masks.mkv per clip from saved poses, cameras and game models."""

import argparse
import json
from itertools import groupby
from pathlib import Path

from dataset.annotations.assets.export import get_assets_path
from dataset.annotations.masks.masks import render_mask_clips


def main():
    """Find captured clips and save their mask videos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Rendered clip, round, match or dataset directory")
    parser.add_argument("--assets", type=Path, help="Override the local assets directory selected from the recorded game build")
    parser.add_argument("--map_mesh", type=Path, help="Override the map geometry; defaults to <assets>/maps/<map>.mesh")
    parser.add_argument("--output", type=Path, help="Output directory; defaults to annotations inside each clip")
    parser.add_argument("--workers", type=int, default=6, help="Number of mask processes; each uses its own graphics context")

    args = parser.parse_args()

    if (args.input / "poses.parquet").is_file():
        clip_paths = [args.input]
    else:
        clip_paths = sorted(path.parent for path in args.input.rglob("pov=*/poses.parquet"))

    if not clip_paths:
        parser.error("No clips with poses.parquet found under --input")

    if args.workers < 1:
        parser.error("--workers must be at least one")

    # Use each match's recorded build and map to find its exported assets.
    for match_path, group in groupby(clip_paths, key=lambda path: path.parent.parent):
        clips = list(group)
        if args.assets is None or args.map_mesh is None:
            metadata = json.loads((match_path / "metadata.json").read_text())
        assets = args.assets or get_assets_path(metadata["game_builds"][0])
        map_mesh = args.map_mesh or assets / "maps" / f"{metadata['map']}.mesh"

        output_paths = [args.output / path.relative_to(args.input) for path in clips] if args.output is not None else None
        outputs = render_mask_clips(clips, assets, map_mesh, output_paths, workers=args.workers)
        for clip_path, output in zip(clips, outputs):
            print(f"Saved masks for {clip_path} to {output}")


if __name__ == "__main__":
    main()
