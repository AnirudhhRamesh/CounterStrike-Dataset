"""Verify captured matches and return tables containing only passing rounds."""

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from dataset.utils import (
    get_capture_end_tick,
    get_clip_path,
    get_match_path,
    read_match_table,
    sha256,
)
from dataset.postprocessing.verification.media import check_round

DEFAULT_CONFIG = Path("configs/dataset/verification_config.yaml")


class ClipVerifier:
    """Check rendered clips and keep the passing tables until they are saved."""

    def __init__(self, config=DEFAULT_CONFIG):
        """Read the media-check settings from YAML."""
        self.config = yaml.safe_load(Path(config).read_text())
        if self.config["decoder"] not in ("cpu", "cuda"):
            raise ValueError("decoder must be cpu or cuda")

        if self.config["fps"] != 32:
            raise ValueError("Dataset QA currently requires 32 FPS")

        self.matches = self.rounds = self.clips = None
        self.checked_clips = self.planned_clips = None
        self.total_rounds = 0
        self.flagged_clips = 0

    def verify(self, dataset_path, match_id=None, *, on_status=None):
        """Read captured matches and return passing matches, rounds and clips without writing files."""
        root = Path(dataset_path).resolve()
        self.matches = self.rounds = self.clips = None
        self.checked_clips = self.planned_clips = None
        self.total_rounds = 0
        self.flagged_clips = 0

        results, planned = [], []
        for match in sorted((root / "clips").glob("map=*/match=*")):
            if match_id is not None and match.name != f"match={match_id}":
                continue

            rows, clips = self._verify_match(match, match.relative_to(root), on_status=on_status)
            results.extend(rows)
            planned.extend(clips)

        if not results:
            raise ValueError(f"No captured matches found under {root}")

        # Keep complete rounds only when every clip passes the configured checks.
        results = pd.DataFrame(results)
        if results.sample_key.duplicated().any():
            raise ValueError("Duplicate QA sample keys")

        self.checked_clips = results
        passed = results.groupby(["match_id", "round_id"])["included"].transform("all")
        counts = results.loc[passed, [
            "match_id", "round_id", "pov_id", "decoded_video_frames", "decoded_audio_samples_per_channel",
            "audio_sample_rate", "audio_channels",
        ]]

        self.planned_clips = pd.DataFrame(planned)
        clips = self.planned_clips.merge(counts, on=["match_id", "round_id", "pov_id"], validate="one_to_one")
        clips = clips.rename(columns={"decoded_video_frames": "num_frames", "decoded_audio_samples_per_channel": "num_audio_samples"})
        for column in ("num_frames", "num_audio_samples", "audio_sample_rate", "audio_channels"):
            clips[column] = clips[column].astype("int64")
        clips["duration_seconds"] = clips.num_frames / clips.fps
        clips = clips.sort_values(["match_id", "round_id", "pov_id"]).reset_index(drop=True)

        rounds = clips.groupby(["match_id", "round_id"], as_index=False).agg(
            num_clips=("pov_id", "size"), num_frames=("num_frames", "sum"), duration_seconds=("duration_seconds", "sum"),
        )
        matches = clips.groupby(["match_id", "map"], as_index=False, dropna=False).agg(
            num_clips=("pov_id", "size"), num_frames=("num_frames", "sum"), num_rounds=("round_id", "nunique"),
            duration_seconds=("duration_seconds", "sum"), demo_sha256=("demo_sha256", "first"),
        )

        matches["hltv_url"] = pd.Series(pd.NA, index=matches.index, dtype="string")
        previous_path = root / "metadata/matches.parquet"
        if previous_path.exists():
            previous = pd.read_parquet(previous_path)
            if "hltv_url" in previous:
                matches["hltv_url"] = matches.match_id.map(previous.set_index("match_id").hltv_url).astype("string")

        self.matches, self.rounds, self.clips = matches, rounds, clips
        self.total_rounds = len(results[["match_id", "round_id"]].drop_duplicates())
        self.flagged_clips = int((~results.included).sum())
        return matches, rounds, clips

    def write_reports(self, dataset_path):
        """Save each clip's checks and errors before writing filtered metadata."""
        if self.checked_clips is None or self.planned_clips is None:
            raise RuntimeError("Call verify() before writing reports")

        paths = []
        for (map_name, match_id), _ in self.planned_clips.groupby(["map", "match_id"], sort=True):
            checks = self.checked_clips[self.checked_clips.match_id.eq(match_id)].sort_values(["round_id", "pov_id"])
            rounds = [dict(round_idx=int(index), included=bool(group.included.all()),
                           flags=sorted({flag for flags in group["flags"] for flag in flags}))
                      for index, group in checks.groupby("round_id", sort=True)]
            clips = json.loads(checks.to_json(orient="records"))
            movement_review = [clip["sample_key"] for clip in clips if clip.get("movement_without_input_intervals")]
            report = dict(match_id=match_id, config=self.config, rounds=rounds, movement_review_clips=movement_review, clips=clips)
            path = Path(dataset_path) / "clips" / get_match_path(map_name, match_id) / "verification.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".json.tmp")
            try:
                temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            paths.append(path)
        return paths

    def write_manifests(self, dataset_path, append=False):
        """Save verified counts in the match clip tables and release metadata."""
        if self.matches is None:
            raise RuntimeError("Call verify() before writing manifests")

        self._write_clip_tables(Path(dataset_path))
        metadata_path = Path(dataset_path) / "metadata"
        metadata_path.mkdir(parents=True, exist_ok=True)
        for name, table in (("matches", self.matches), ("rounds", self.rounds), ("clips", self.clips)):
            path = metadata_path / f"{name}.parquet"
            if append and path.exists():
                previous = pd.read_parquet(path)
                previous = previous[~previous.match_id.isin(self.checked_clips.match_id.unique())]
                table = pd.concat([previous, table], ignore_index=True)

            temporary = path.with_suffix(".tmp.parquet")
            try:
                table.to_parquet(temporary, index=False)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return dict(
            included_rounds=len(self.rounds), excluded_rounds=self.total_rounds - len(self.rounds),
            included_clips=len(self.clips), flagged_clips=self.flagged_clips, metadata_path=metadata_path,
        )

    def _write_clip_tables(self, dataset_path):
        """Add verified timing, decoded counts and exclusion reasons to each match's clip table."""
        if self.checked_clips is None:
            return

        count_fields = {"decoded_video_frames": "num_frames", "decoded_audio_samples_per_channel": "num_audio_samples",
                        "audio_sample_rate": "audio_sample_rate", "audio_channels": "audio_channels"}
        for match_path in sorted((dataset_path / "clips").glob("map=*/match=*")):
            match_id = match_path.name.removeprefix("match=")
            if match_id not in set(self.checked_clips.match_id):
                continue

            verified = self.clips[self.clips.match_id.eq(match_id)]
            checks = self.checked_clips[self.checked_clips.match_id.eq(match_id)]
            path = match_path / "clips.parquet"
            original = pq.ParquetFile(path).read()
            clips = original.to_pandas()

            fields = ["frame0_tick", "fps", "frame_tick_stride", "num_frames", "num_audio_samples", "audio_sample_rate", "audio_channels", "included", "flags"]
            clips = clips.drop(columns=fields, errors="ignore")
            counts = checks[["round_id", "pov_id", *count_fields]].rename(columns={"round_id": "round_idx", "pov_id": "pov_idx", **count_fields})
            clips = clips.merge(counts, on=["round_idx", "pov_idx"], how="left", validate="one_to_one")
            plans = self.planned_clips if self.planned_clips is not None else self.clips
            timing = plans[plans.match_id.eq(match_id)][["round_idx", "pov_idx", "frame0_tick", "fps", "frame_tick_stride"]]
            clips = clips.merge(timing, on=["round_idx", "pov_idx"], how="left", validate="one_to_one")
            for field in ["frame0_tick", "fps", "frame_tick_stride", *count_fields.values()]:
                clips[field] = clips[field].astype("Int64")

            included = set(zip(verified.round_idx, verified.pov_idx))
            clips["included"] = [(row.round_idx, row.pov_idx) in included for row in clips.itertuples()]
            reasons = checks.groupby("round_id")["flags"].agg(lambda rows: sorted({flag for flags in rows for flag in flags}))
            clips["flags"] = clips.round_idx.map(reasons)
            clips["duration_seconds"] = clips.num_frames / clips.fps

            table = pa.Table.from_pandas(clips, preserve_index=False)
            table = table.set_column(table.schema.get_field_index("flags"), "flags", pa.array(clips["flags"], type=pa.list_(pa.string())))
            schema_metadata = {**(table.schema.metadata or {}), **{key: value for key, value in (original.schema.metadata or {}).items() if key != b"pandas"}}
            table = table.replace_schema_metadata(schema_metadata)
            temporary = path.with_suffix(".tmp.parquet")
            try:
                pq.write_table(table, temporary, compression="zstd")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

            # Keep the prepared match usable for a later render or verification run.
            preparation = match_path / "preparation.json"
            if preparation.exists():
                metadata = json.loads(preparation.read_text())
                metadata["files"]["clips.parquet"] = sha256(path)
                temporary = preparation.with_suffix(".tmp.json")
                temporary.write_text(json.dumps(metadata, indent=2) + "\n")
                temporary.replace(preparation)

    def _verify_match(self, match, relative, *, on_status=None):
        """Compare preprocessing and render records, then decode media and check labels."""
        config = self.config
        clips = pq.read_table(match / "clips.parquet", partitioning=None).to_pandas()
        required = {"match_id", "map", "round_idx", "pov_idx", "player_id", "team_side", "start_tick", "end_tick", "round_end_tick", "death_tick"}
        if not required.issubset(clips.columns) or clips.empty:
            raise ValueError(f"Missing clip plan columns or empty plan: {relative}")

        if clips[["round_idx", "pov_idx"]].isna().any().any() or clips.duplicated(["round_idx", "pov_idx"]).any():
            raise ValueError(f"Invalid round/POV keys: {relative}")

        match_id = relative.name.removeprefix("match=")
        map_name = relative.parent.name.removeprefix("map=")
        if not clips.match_id.eq(match_id).all() or not clips["map"].eq(map_name).all():
            raise ValueError(f"Clip identities differ from match directory: {relative}")

        render_table = pq.read_table(match / "render.parquet", partitioning=None).to_pandas()
        rendered = render_table.set_index(["round_idx", "pov_idx"]).to_dict("index")

        try:
            labels = (read_match_table(match, "actions"), read_match_table(match, "state"))
        except (OSError, ValueError, KeyError) as error:
            labels = str(error)

        if on_status is not None:
            on_status(f"0/{len(clips)} clips checked")

        # Check every round again; verification does not save or reuse results.
        results, planned = [], []
        for round_idx, group in clips.groupby("round_idx", sort=True):
            round_idx = int(round_idx)
            captures, valid = [], {}
            for row in group.to_dict("records"):
                pov_idx = int(row["pov_idx"])
                folder = match / get_clip_path(round_idx, pov_idx)
                capture = rendered.get((round_idx, pov_idx), {})
                # Keep preprocessing boundaries separate from the renderer's requested interval.
                captured = {**row, **capture, "start_tick": row["start_tick"], "end_tick": row["end_tick"]}
                metadata, valid[pov_idx] = self._capture_metadata(captured, match_id, round_idx, pov_idx)
                captures.append((folder, metadata))
                clip_path = str(relative / get_clip_path(round_idx, pov_idx))
                planned.append(dict(
                    match_id=match_id, map=map_name, demo_sha256=row.get("demo_sha256"), round_id=round_idx, pov_id=pov_idx,
                    sample_key=metadata["sample_key"], round_idx=round_idx, pov_idx=pov_idx,
                    player_id=row["player_id"], team_side=row["team_side"],
                    clip_path=clip_path,
                    frame0_tick=metadata["frame0_tick"] if valid[pov_idx] else None, fps=metadata["fps"], frame_tick_stride=metadata["frame_tick_stride"],
                ))

            def report_clip(checked):
                on_status(f"{len(results) + checked}/{len(clips)} clips checked · Round {round_idx + 1}")

            rows, _ = check_round(captures, config, config["decoder"], group.pov_idx.tolist(), labels=labels,
                                  on_clip_checked=report_clip if on_status is not None else None)
            ten_povs = len(group) == 10 and set(group.pov_idx) == set(range(10))
            complete = ten_povs and all(valid.values())
            for row in rows:
                if not valid[row["pov_id"]]:
                    row["flags"].append("capture_metadata")

                if not complete:
                    row["round_complete"] = False
                    row["flags"].append("incomplete_round")

                row["flags"] = sorted(set(row["flags"]))
                row["included"] = not row["flags"]
            results.extend(rows)
        return results, planned

    def _capture_metadata(self, row, match_id, round_idx, pov_idx):
        """Keep invalid capture details available for the checks that reject the round."""
        metadata = dict(row)
        valid = True
        try:
            start = int(row["start_tick"])
            end = get_capture_end_tick(row, row["fps"])
            frame0, frames = int(row["frame0_tick"]), int(row["frames"])
            valid = (
                row["match_id"] == match_id and int(row["round_idx"]) == round_idx
                and int(row["pov_idx"]) == pov_idx and row["status"] == "complete"
                and row["fps"] == 32 and row["frame_tick_stride"] == 2
                and end > start and (end - start) % 2 == 0
                and frames == (end - start) // 2 and 0 <= frame0 - start <= 1
                and int(row["width"]) > 0 and int(row["height"]) > 0
                and int(row["requested_start_tick"]) == start and int(row["requested_end_tick"]) == end
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            metadata.update(frame0_tick=0, frames=0, fps=32, frame_tick_stride=2)

        metadata.update(
            match_id=match_id, round_id=round_idx, round_idx=round_idx, pov_idx=pov_idx,
            sample_key=f"match_{match_id}__r{round_idx:03d}_p{pov_idx:02d}",
        )
        return metadata, bool(valid)
