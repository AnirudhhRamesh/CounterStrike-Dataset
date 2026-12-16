"""Preprocess demos, render clips, then check, annotate and pack local recordings."""

import json
import sys
import time
from functools import partial
from pathlib import Path

import yaml
from renderer.render import CS2DemoRenderer
from tqdm import tqdm

from dataset.annotations.annotate_dataset import DataAnnotator
from dataset.release import finalize_dataset, validate_release_folder
from dataset.preprocessing.preprocessor import DatasetPreprocessor
from dataset.postprocessing.postprocessor import DatasetPostprocessor
from dataset.utils import active_capture_seconds, discover_demos, get_match_path, sha256, write_json

DEFAULT_CONFIG = Path("configs/dataset/pipeline.yaml")
STAGES = ("preprocess", "render", "postprocess", "annotate", "pack")
CONFIG_FILES = ("demo_config", "render_config", "verification_config", "annotation_config")


class DatasetPipeline:
    """Process local files through the same stages used by local and cloud workers."""

    def __init__(self, output, config=DEFAULT_CONFIG):
        output = Path(output).resolve()
        self.work = output / "work"
        self.dataset = self.release_path(output)
        self.config = yaml.safe_load(Path(config).read_text())

        # Reusing recordings assumes the same processing and capture settings.
        settings = dict(pipeline=self.config, components={name: yaml.safe_load(Path(self.config[name]).read_text()) for name in CONFIG_FILES})
        path = self.work / "settings.json"
        if path.exists() and json.loads(path.read_text()) != settings:
            raise ValueError("Use a new output directory after changing pipeline settings")
        write_json(path, settings)

    @staticmethod
    def release_path(output):
        """Locate the public dataset inside a local run folder."""
        return Path(output) / "dataset"

    def preprocess_demo(self, demo_path, *, on_status=None):
        """Check a demo and save its accepted clips and label tables."""
        processor = DatasetPreprocessor(self.work, self.config["demo_config"])
        result = processor.process(demo_path, on_status=on_status)
        clips_root = self.work / "dataset" / "clips"
        match = clips_root / get_match_path(result["map"], result["match_id"])
        write_json(match / "preprocess.json", result)

        # This manifest is an output; callers do not need to prepare one beforehand.
        results = [json.loads(path.read_text()) for path in sorted(clips_root.glob("map=*/match=*/preprocess.json"))]
        processor.write_manifest(results)
        return result

    def render_match(self, demo_path, match_path, on_complete=None, *, on_status=None):
        """Render a preprocessed match and report clips as they finish."""
        match = Path(match_path)
        prepared = json.loads((match / "preprocess.json").read_text())
        if not prepared["total_clips"]:
            return dict(prepared, excluded=True)

        capture_path = match / "capture.json"
        if capture_path.exists():
            return dict(json.loads(capture_path.read_text()), timing_complete=False, active_fps=None, render_stage_fps=None)

        row = dict(prepared, demo_path=str(Path(demo_path).resolve()), prepared_path=str(match.resolve()))
        renderer = CS2DemoRenderer(self.config["render_config"])
        clips = renderer.get_player_clips(row["demo_path"], match / "clips.parquet")
        clips_root = self.work / "dataset" / "clips"
        reused = any((clips_root / clip.clip_path / "metadata.json").exists() for clip in clips)
        started = time.monotonic()
        captured = renderer.render_clips(clips, clips_root, on_complete=on_complete, on_status=on_status)
        renderer.generate_match_metadata(row["demo_path"], clips_root, match / "clips.parquet", rendered_clips=[metadata for _, metadata in captured])
        metadata = [item for _, item in captured]
        result = dict(row, row=row, render_config=renderer.config, captured_frames=sum(item["frames"] for item in metadata),
                      capture_intervals=[[item["profiling"]["gpu_capture_start_monotonic"], item["profiling"]["gpu_capture_end_monotonic"]] for item in metadata],
                      render_seconds=time.monotonic() - started)
        active = active_capture_seconds(result["capture_intervals"])
        result.update(timing_complete=not reused, active_fps=result["captured_frames"] / active if active and not reused else None,
                      render_stage_fps=result["captured_frames"] / result["render_seconds"] if not reused and result["render_seconds"] else None)
        write_json(capture_path, result)
        return result

    def postprocess_match(self, match_path, *, on_status=None):
        """Check one rendered match through the postprocessor."""
        processor = DatasetPostprocessor(self.work, self.config)
        return processor.process_match(match_path, on_status=on_status)

    def annotate_match(self, match_path, *, on_status=None):
        """Generate annotations from an existing match without repeating QA or capture."""
        annotator = DataAnnotator(self.config["annotation_config"], assets=self.config.get("annotation_assets"),
                                  map_geometry=self.config.get("map_geometry"), mask_workers=self.config.get("mask_workers", 6))
        stage = "all" if self.config.get("generate_boxes", True) else "masks"
        return annotator.annotate_dataset(self.work, match_path, stage=stage, on_status=on_status)

    def pack_match(self, match_path, output, *, on_status=None):
        """Pack a verified and annotated match into shards."""
        processor = DatasetPostprocessor(self.work, self.config)
        return processor.pack_match(match_path, output, on_status=on_status)

    def run(self, demos_path=None, stage="all"):
        """Run the selected stages on a local demos folder and retain their outputs."""
        if stage not in (*STAGES, "all", "finalize"):
            raise ValueError("Use preprocess, render, postprocess, annotate, pack, all or finalize")

        started = time.monotonic()
        demos = []
        if stage in ("preprocess", "all"):
            demos = discover_demos(demos_path)
            suffix = "" if len(demos) == 1 else "s"
            tqdm.write(f"Discovered {len(demos)} demo{suffix}", file=sys.stderr)

        operations = (
            ("preprocess", "Preprocessing", "demo"),
            ("render", "Rendering", "clip"),
            ("postprocess", "Verifying media", "match"),
            ("annotate", "Generating annotations", "match"),
            ("pack", "Packing shards", "match"),
        )
        live_terminal = sys.stderr.isatty()
        bars = {}
        try:
            for name, description, unit in operations:
                if stage in (name, "all"):
                    bars[name] = tqdm(
                        total=None, desc=description, unit=unit, position=len(bars) if live_terminal else 0,
                        dynamic_ncols=True, bar_format="{desc}  pending",
                    )

            results = self._run_stages(stage, demos, bars, live_terminal)
        finally:
            # Close top to bottom so tqdm leaves each row in its original order.
            for progress in bars.values():
                progress.close()

        if stage in ("pack", "all", "finalize"):
            manifest_path = self.dataset / "release.json"
            manifest_path.unlink(missing_ok=True)
            paths = finalize_dataset(self.work / "dataset" / "match-results", self.dataset)

            if any(path.name == "shards.parquet" for path in paths):
                validate_release_folder(self.dataset)
                files = [dict(path=path.relative_to(self.dataset).as_posix(), sha256=sha256(path)) for path in paths]
                write_json(manifest_path, dict(files=files))

        summary = dict(stage=stage, matches=results, elapsed_seconds=time.monotonic() - started,
                       verified_pov_hours=sum(row.get("verified_pov_hours", 0) for row in results))
        write_json(self.work / f"{stage}_summary.json", summary)
        return summary

    def _run_stages(self, stage, demos, bars, live_terminal):
        """Update one progress row per stage while processing the batch."""
        clips_root = self.work / "dataset" / "clips"
        results = []
        if "preprocess" in bars:
            results = self._run_with_progress(bars["preprocess"], demos, self.preprocess_demo, live_terminal)

        if "render" in bars:
            paths = sorted(clips_root.glob("map=*/match=*/preprocess.json"))
            if not paths:
                raise FileNotFoundError("Run preprocessing before rendering")
            rows = [json.loads(path.read_text()) for path in paths]
            progress = bars["render"]
            self._start_progress(progress, sum(row["total_clips"] for row in rows))
            results = []
            for index, (path, row) in enumerate(zip(paths, rows), start=1):
                match_label = f"Rendering {index}/{len(paths)} ({row['match_id']})"
                last_status = None

                def render_status(status):
                    nonlocal last_status
                    if live_terminal or status != last_status:
                        progress.set_description_str(f"{match_label}: {status}")
                        last_status = status

                def clip_completed(completed):
                    nonlocal last_status
                    if last_status != "capturing clips":
                        progress.set_description_str(f"{match_label}: capturing clips", refresh=False)
                        last_status = "capturing clips"
                    progress.update(len(completed))

                if not row["total_clips"] or (path.parent / "capture.json").exists():
                    status = "using saved capture" if row["total_clips"] else "no clips to render"
                    render_status(status)
                    results.append(self.render_match(row["demo_path"], path.parent))
                    progress.update(row["total_clips"])
                    continue

                render_status("preparing render")
                results.append(self.render_match(row["demo_path"], path.parent, on_complete=clip_completed, on_status=render_status))
            progress.set_description_str("Rendering", refresh=False)
            self._finish_progress(progress)

        operations = (
            ("postprocess", self.postprocess_match),
            ("annotate", self.annotate_match),
            ("pack", partial(self.pack_match, output=self.dataset)),
        )
        for name, operation in operations:
            if name not in bars:
                continue
            paths = sorted(clips_root.glob("map=*/match=*/capture.json"))
            if not paths and stage == name:
                raise FileNotFoundError("Render accepted matches before running this stage")
            results = self._run_with_progress(bars[name], [path.parent for path in paths], operation, live_terminal)
        return results

    def _run_with_progress(self, progress, inputs, operation, live_terminal):
        """Show the current task and its status on the stage's row."""
        description = progress.desc
        self._start_progress(progress, len(inputs))
        results = []
        for index, path in enumerate(inputs, start=1):
            task = f"{description} {index}/{len(inputs)}"

            def show_status(status):
                if live_terminal:
                    progress.set_description_str(f"{task}: {status}")

            results.append(operation(path, on_status=show_status))
            progress.set_description_str(description, refresh=False)
            progress.update()

        self._finish_progress(progress)
        return results

    @staticmethod
    def _start_progress(progress, total):
        """Replace a pending row with its task count and reset its stage timer."""
        progress.bar_format = None
        progress.reset(total=total)

    @staticmethod
    def _finish_progress(progress):
        """Keep the completed count and elapsed time visible."""
        progress.bar_format = str(progress) if progress.total else "{desc}  no work"
        progress.refresh()
