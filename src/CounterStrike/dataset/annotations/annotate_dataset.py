"""Add annotations to captured matches."""

import json
import time
from pathlib import Path

import pandas as pd
import yaml

from dataset.annotations.assets.export import prepare_mask_assets
from dataset.annotations.masks.boxes import generate_boxes
from dataset.utils import get_clip_path, write_json

DEFAULT_CONFIG = Path("configs/annotations/annotation_config.yaml")


class DataAnnotator:
    """Add annotations to clips that passed QA."""

    def __init__(self, config=DEFAULT_CONFIG, *, assets=None, map_geometry=None, mask_workers=6):
        self.config = yaml.safe_load(Path(config).read_text())
        self.asset_paths = assets or {}
        self.map_geometry = map_geometry
        self.mask_workers = mask_workers

    def annotate_dataset(self, output_path, match_path, stage="all", *, on_status=None):
        """Run one annotation stage or all implemented stages on clips that passed QA."""
        if stage not in ("all", "boxes", "masks", "reasonings"):
            raise ValueError("Use all, boxes, masks or reasonings")

        draw_boxes = stage in ("all", "boxes")
        draw_reasonings = stage == "reasonings"
        output_path, match_path = Path(output_path), Path(match_path)
        dataset = output_path / "dataset"
        capture = json.loads((match_path / "capture.json").read_text())
        row, render_config = capture["row"], capture["render_config"]
        match_id = row["match_id"]
        draw_masks = stage in ("all", "masks") and render_config.get("capture_poses", False)
        clips = None
        if draw_boxes or draw_masks or draw_reasonings:
            # QA lists clips here only when every POV in the round passed.
            clips = pd.read_parquet(dataset / "metadata/clips.parquet", filters=[("match_id", "=", match_id)])

        timings = {}
        if clips is not None and not clips.empty:
            started = time.monotonic()
            assets = None
            if draw_masks:
                if on_status is not None:
                    on_status("Preparing mask assets")
                assets = prepare_mask_assets(output_path, match_path, row, render_config, self.asset_paths, self.map_geometry, clips=clips, show_progress=on_status is None)

            if draw_boxes:
                map_mesh = assets / "maps" / f"{row['map']}.mesh" if assets is not None else None
                generate_boxes(dataset, clips, {match_id: row["demo_path"]}, self.config, map_mesh=map_mesh, on_status=on_status)
                timings["boxes_seconds"] = time.monotonic() - started
                started = time.monotonic()

            if draw_masks:
                self.generate_masks(match_path, clips, assets, on_status=on_status)
                timings["masks_seconds"] = time.monotonic() - started

            if draw_reasonings:
                started = time.monotonic()
                self.generate_reasonings(match_path, clips)
                timings["reasonings_seconds"] = time.monotonic() - started

        result = dict(row, timings=timings)
        write_json(match_path / "annotations.json", result)
        return result

    def generate_masks(self, match_path, clips, assets, *, on_status=None):
        """Draw and check masks for each selected clip."""
        from dataset.annotations.masks.masks import render_mask_clips

        match_path, assets = Path(match_path), Path(assets)
        paths = [match_path / get_clip_path(clip.round_idx, clip.pov_idx) for clip in clips.itertuples()]
        map_name = json.loads((match_path / "metadata.json").read_text())["map"]
        return render_mask_clips(paths, assets, assets / "maps" / f"{map_name}.mesh", output_paths=[path / "annotations" for path in paths], workers=self.mask_workers, on_status=on_status)

    def generate_reasonings(self, match_path, clips):
        """Generate reasoning annotations for the selected clips."""
        raise NotImplementedError("Not implemented yet")
