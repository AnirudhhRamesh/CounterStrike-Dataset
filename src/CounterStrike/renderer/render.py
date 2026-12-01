"""Render clips from clips.parquet and save their settings and timing."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from renderer.container import ContainerManager
from renderer.utils import (
    get_capture_end_tick,
    get_clip_path,
    get_match_path,
    ticks_per_frame,
    write_json,
)

DEFAULT_CONFIG = Path("configs/renderer/render.yaml")


@dataclass(frozen=True)
class Clip:
    """The demo, player slot and tick range to render."""

    demo_path: Path
    match_id: str
    map_name: str
    team_side: str
    round_idx: int
    pov_idx: int
    player_slot: int
    start_tick: int
    end_tick: int
    death_tick: int | None = None
    demo_sha256: str = ""
    fps: int = 32

    @property
    def key(self):
        return f"r{self.round_idx:03d}_p{self.pov_idx:02d}"

    @property
    def clip_path(self):
        return get_match_path(self.map_name, self.match_id) / get_clip_path(self.round_idx, self.pov_idx)

    def to_dict(self):
        """Return the clip IDs, requested ticks and frame count."""
        frame_tick_stride = ticks_per_frame(self.fps)
        return dict(
            sample_key=f"match_{self.match_id}__{self.key}", clip_id=self.key,
            match_id=self.match_id, round_idx=self.round_idx, round_id=self.round_idx,
            pov_idx=self.pov_idx, player_id=self.pov_idx, team_side=self.team_side,
            requested_start_tick=self.start_tick, requested_end_tick=self.end_tick,
            frames=(self.end_tick - self.start_tick) // frame_tick_stride,
            fps=self.fps,
            frame_tick_stride=frame_tick_stride,
        )


class CS2DemoRenderer:
    """Read clips.parquet, render video and audio, and save the results."""

    def __init__(self, config=DEFAULT_CONFIG):
        # Read settings from a YAML file for local runs or a dictionary for AWS jobs.
        self.config = config if isinstance(config, dict) else yaml.safe_load(Path(config).read_text())

    def get_player_clips(self, demo_path, clips_path):
        """Read clips.parquet and shorten each tick range to fit whole video frames."""
        demo_path = Path(demo_path).resolve()
        fps = self.config["video"]["fps"]
        clips_table = pq.read_table(clips_path, partitioning=None).to_pylist()
        return [
            Clip(
                demo_path=demo_path, match_id=row["match_id"],
                demo_sha256=row["demo_sha256"],
                map_name=row["map"],
                team_side=row["team_side"],
                round_idx=row["round_idx"],
                pov_idx=row["pov_idx"],
                player_slot=row["player_slot"],
                start_tick=row["start_tick"],
                end_tick=get_capture_end_tick(row, fps),
                death_tick=row["death_tick"],
                fps=fps,
            )
            for row in clips_table
        ]

    def render_clips(self, clips, output_path, *, on_complete=None, on_status=None):
        """Render clips under the dataset root and return their paths and metadata."""
        output_path = Path(output_path).resolve()
        if not clips:
            return []

        # Reuse clips with metadata.json so interrupted runs can continue.
        results = {}
        pending_clips, pending_paths = [], []
        for clip in clips:
            clip_path = output_path / clip.clip_path
            metadata_path = clip_path / "metadata.json"
            if metadata_path.exists():
                results[clip.clip_path] = (clip_path, json.loads(metadata_path.read_text()))
            else:
                clip_path.mkdir(parents=True, exist_ok=True)
                pending_clips.append(clip)
                pending_paths.append(clip_path)

        # Include clips from earlier runs in the progress updates.
        if on_complete is not None and results:
            on_complete(list(results.values()))

        if not pending_clips:
            return [results[clip.clip_path] for clip in clips]

        manager = ContainerManager(self.config)
        completed = manager.render_clips(pending_clips, pending_paths, on_complete=on_complete, on_status=on_status)

        for clip_path, metadata in completed:
            results[clip_path.relative_to(output_path)] = (clip_path, metadata)

        return [results[clip.clip_path] for clip in clips]

    def generate_match_metadata(self, demo_path, output_path, clips_path, *, rendered_clips=None):
        """Write clip results to render.parquet and match settings to metadata.json."""
        demo_path = Path(demo_path).resolve()
        output_path = Path(output_path).resolve()

        clips = self.get_player_clips(demo_path=demo_path, clips_path=clips_path)

        match = clips[0]
        match_path = output_path / get_match_path(match.map_name, match.match_id)
        match_path.mkdir(parents=True, exist_ok=True)

        # Read local metadata when results were not supplied by the AWS worker.
        if rendered_clips is None:
            rendered_clips = []
            for clip in clips:
                metadata_path = output_path / clip.clip_path / "metadata.json"
                if metadata_path.exists():
                    rendered_clips.append(json.loads(metadata_path.read_text()))

        # Add results to each planned clip and mark unfinished clips as pending.
        completed = {capture["clip_id"]: capture for capture in rendered_clips}
        render_table = pd.DataFrame([
            {
                **clip.to_dict(),
                "demo_sha256": clip.demo_sha256, "map": clip.map_name,
                "frame0_tick": None, "status": "pending",
                **completed.get(clip.key, {}),
            }
            for clip in clips
        ])
        render_table["frame0_tick"] = render_table.frame0_tick.astype("Int64")

        # Collect the game versions and graphics settings used for this match.
        game_builds, video_settings = [], []
        for capture in rendered_clips:
            build = capture.get("game_build")
            if build and build not in game_builds:
                game_builds.append(build)
            settings = capture.get("configured_video_settings")
            if settings and settings not in video_settings:
                video_settings.append(settings)

        metadata = dict(
            match_id=match.match_id, demo_sha256=match.demo_sha256, map=match.map_name,
            tick_rate=64, game_builds=game_builds, configured_video_settings=video_settings,
            render_config=self.config,
            fov_lookup=json.loads(Path("configs/renderer/fov_calculations.json").read_text()),
            expected_clips=len(clips), complete=len(rendered_clips) == len(clips),
        )

        # Write render.parquet and metadata.json in the match directory.
        names = ["render.parquet", "metadata.json"]
        table = pa.Table.from_pandas(render_table, preserve_index=False)
        pq.write_table(table, match_path / "render.parquet", compression="zstd")
        write_json(match_path / "metadata.json", metadata)
        return [match_path / name for name in names]
