"""Render the clips selected during demo preprocessing."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from tqdm import tqdm

from renderer.render import DEFAULT_CONFIG, CS2DemoRenderer
from renderer.utils import get_match_path


def main():
    """Read a preprocessed demo manifest, render its clips and save capture results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Preprocessed manifest containing local demo paths, maps and match IDs")
    parser.add_argument("--output", type=Path, default=Path("datasets/counterstrike"), help="Shared dataset root containing each match's preprocessed clips.parquet")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Game rendering settings, including resolution and frame rate")

    parser.add_argument("--round", type=int, help="Zero-based round; partial matches remain incomplete")
    parser.add_argument("--pov", type=int, help="Zero-based POV index")

    args = parser.parse_args()

    if args.round is not None and args.round < 0:
        parser.error("--round must be nonnegative")

    if args.pov is not None and args.pov < 0:
        parser.error("--pov must be nonnegative")

    demos = pq.read_table(args.manifest).to_pylist()
    renderer = CS2DemoRenderer(config=args.config)

    # Read each demo's preprocessed players and tick ranges.
    for demo in demos:
        demo_path = Path(demo["demo_path"])
        clips_path = args.output / get_match_path(demo["map"], demo["match_id"]) / "clips.parquet"
        clips = renderer.get_player_clips(demo_path=demo_path, clips_path=clips_path)

        # Optionally render one round or POV while retaining the full match selection.
        if args.round is not None:
            clips = [clip for clip in clips if clip.round_idx == args.round]

        if args.pov is not None:
            clips = [clip for clip in clips if clip.pov_idx == args.pov]

        with tqdm(total=len(clips), desc=demo_path.stem, unit="clip", dynamic_ncols=True) as progress:
            renderer.render_clips(clips=clips, output_path=args.output, on_complete=lambda completed: progress.update(len(completed)))

        # Save capture timing and settings; preprocessing owns the action/state/event tables.
        renderer.generate_match_metadata(demo_path=demo_path, output_path=args.output, clips_path=clips_path)
        print(f"Finished {demo_path.name}: {len(clips)} clips → {args.output}", flush=True)

    print(f"All {len(demos)} demos finished. Clips saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
