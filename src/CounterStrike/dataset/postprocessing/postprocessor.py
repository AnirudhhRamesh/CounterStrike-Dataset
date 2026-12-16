"""Check rendered clips and pack accepted recordings and annotations into shards."""

import json
import shutil
import time
from pathlib import Path

import pandas as pd

from dataset.release import save_match_metadata
from dataset.utils import get_match_path, write_json
from dataset.postprocessing.normalization import compute_normalization_stats
from dataset.postprocessing.packing import pack_webdataset
from dataset.postprocessing.tables import write_release_labels
from dataset.postprocessing.verification.clip_verifier import ClipVerifier


class DatasetPostprocessor:
    """Verify rendered matches and pack their completed recordings and annotations."""

    def __init__(self, output_path, config):
        self.output = Path(output_path)
        self.dataset = self.output / "dataset"
        self.config = config

    def process_match(self, match_path, *, on_status=None):
        """Check a captured match and record which clips passed."""
        match = Path(match_path)
        capture = json.loads((match / "capture.json").read_text())
        row = capture["row"]
        result_path = match / "postprocess.json"
        if result_path.exists():
            if on_status is not None:
                on_status("Using saved verification")
            return json.loads(result_path.read_text())

        started = time.monotonic()
        verifier = ClipVerifier(self.config["verification_config"])
        verifier.verify(self.dataset, match_id=row["match_id"], on_status=on_status)
        if on_status is not None:
            on_status("Writing verification reports")

        verifier.write_reports(self.dataset)
        stats = verifier.write_manifests(self.dataset, append=True)
        timings = dict(verification_seconds=time.monotonic() - started)

        result = dict(row, included_rounds=stats["included_rounds"], excluded_rounds=stats["excluded_rounds"],
                      included_clips=stats["included_clips"], flagged_clips=stats["flagged_clips"], verified_frames=int(verifier.clips.num_frames.sum()),
                      verified_pov_hours=float(verifier.clips.duration_seconds.sum() / 3600), captured_frames=capture["captured_frames"], timings=timings)
        write_json(result_path, result)
        return result

    def pack_match(self, match_path, output, *, on_status=None):
        """Write release tables and shards for a verified and annotated match."""
        match = Path(match_path)
        output = Path(output)
        capture = json.loads((match / "capture.json").read_text())
        row, render_config = capture["row"], capture["render_config"]
        completed = self.output / "completed" / f"{row['match_id']}.json"
        if completed.exists():
            if on_status is not None:
                on_status("Using saved shards")
            return json.loads(completed.read_text())

        result = json.loads((match / "postprocess.json").read_text())
        timings = dict(result["timings"])
        annotations = json.loads((match / "annotations.json").read_text())
        timings.update(annotations["timings"])
        modalities = (["depth"] if render_config.get("capture_depth", False) else []) + (["masks"] if render_config.get("capture_poses", False) else [])

        if result["included_clips"]:
            started = time.monotonic()
            clips_path = self.dataset / "metadata/clips.parquet"
            clips = pd.read_parquet(clips_path, columns=["round_idx"], filters=[("match_id", "=", row["match_id"])])

            if on_status is not None:
                on_status("Writing release tables")
            write_release_labels(
                self.dataset, output, row["map"], row["match_id"], clips.round_idx.unique(),
                include_poses=render_config.get("capture_poses", False),
            )

            relative = get_match_path(row["map"], row["match_id"])
            visibility = Path("annotations") / relative / "visibility.parquet"
            if output != self.dataset and (self.dataset / visibility).is_file():
                destination = output / visibility
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".tmp.parquet")
                try:
                    shutil.copyfile(self.dataset / visibility, temporary)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)

            index = output / "indexes/shards.parquet"
            packed = pd.read_parquet(index).match_id if index.exists() else []
            if row["match_id"] not in set(packed):
                # A pack interrupted before its index was saved can be rebuilt from the recordings.
                unfinished = output / "shards" / relative
                if unfinished.exists():
                    shutil.rmtree(unfinished)
                pack_webdataset(
                    self.dataset, output, clips_path=clips_path, match_id=row["match_id"],
                    seed=self.config["seed"], modalities=modalities, on_status=on_status,
                )
            timings["packing_seconds"] = time.monotonic() - started
            statistics = self.dataset / "indexes/normalization" / f"{row['match_id']}.json"
            if not statistics.exists():
                if on_status is not None:
                    on_status("Computing normalization statistics")
                manifest = self.output / "processing" / f"{row['match_id']}.parquet"
                manifest.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([row]).to_parquet(manifest, index=False)
                write_json(statistics, compute_normalization_stats(output / "shards" / relative, manifest))

        save_match_metadata(self.dataset, row["map"], row["match_id"], output / "indexes/shards.parquet")
        result = dict(result, timings=timings)
        write_json(completed, result)
        return result
