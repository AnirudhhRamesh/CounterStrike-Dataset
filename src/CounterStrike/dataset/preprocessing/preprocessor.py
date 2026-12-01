"""Process local demos and return their match and round results."""

import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from demoparser2 import DemoParser

from dataset.utils import generate_match_id, sha256
from dataset.preprocessing.ammo import FIREARM_IDS, correct_ammo
from dataset.preprocessing.checks import check_match, requires_workshop_addon
from dataset.preprocessing.extract import extract_match_tables, read_demo, write_match_tables

DEFAULT_CONFIG = Path("configs/dataset/demo_config.yaml")

MANIFEST_SCHEMA = pa.schema(
    [
        pa.field("match_id", pa.string(), nullable=False),
        pa.field("demo_sha256", pa.string(), nullable=False),
        pa.field("map", pa.string(), nullable=False),
        pa.field("game_patch_version", pa.string()),
        pa.field("match_date", pa.string()),
        pa.field("demo_path", pa.string(), nullable=False),
        pa.field("total_clips", pa.int64(), nullable=False),
        pa.field("duration_seconds", pa.float64()),
        pa.field("unfiltered_duration_seconds", pa.float64()),
        pa.field("planned_clips", pa.int64(), nullable=False),
        pa.field("excluded_clips", pa.int64(), nullable=False),
        pa.field("prepared_path", pa.string()),
        pa.field("tick_rate", pa.int32()),
        pa.field("clip_ids", pa.list_(pa.string())),
        pa.field("excluded_rounds", pa.list_(pa.struct([("round_idx", pa.int32()), ("flags", pa.list_(pa.string()))]))),
    ]
)



class DatasetPreprocessor:
    """Check demo rounds and prepare their clips and match tables for rendering."""

    def __init__(self, output, config=DEFAULT_CONFIG):
        """Load the demo filters and store the output directory."""
        self.config = yaml.safe_load(Path(config).read_text())
        filter_names = {"min_round_seconds", "max_round_seconds", "death_tail_seconds", "tick_rate", "sample_hz"}
        if not isinstance(self.config, dict) or set(self.config) != filter_names:
            raise ValueError("Demo filter config must contain min_round_seconds, max_round_seconds, death_tail_seconds, tick_rate and sample_hz")

        minimum = self.config["min_round_seconds"]
        maximum = self.config["max_round_seconds"]
        if not (math.isfinite(minimum) and math.isfinite(maximum) and 0 < minimum < maximum):
            raise ValueError("Require 0 < min_round_seconds < max_round_seconds")

        death_tail = self.config["death_tail_seconds"]
        if not math.isfinite(death_tail) or death_tail < 0:
            raise ValueError("death_tail_seconds must be finite and nonnegative")

        if type(self.config["tick_rate"]) is not int or self.config["tick_rate"] != 64:
            raise ValueError("tick_rate must be 64 for CS2 demos and label tables")

        sample_hz = self.config["sample_hz"]
        if not math.isfinite(sample_hz) or not 0 < sample_hz <= self.config["tick_rate"]:
            raise ValueError("sample_hz must be positive and no greater than tick_rate")

        self.output = Path(output).resolve()

    def process(self, demo, *, on_status=None):
        """Read a demo, check its rounds, save passing clips and return its summary."""
        if on_status is not None:
            on_status("Reading replay")

        filename = Path(demo).name
        demo_path = Path(demo).resolve()
        demo_sha256 = sha256(demo_path)
        parser = DemoParser(str(demo_path))
        header = parser.parse_header()
        map_name = header.get("map_name")
        if not map_name or any(not (char.isascii() and (char.isalnum() or char in "_-")) for char in map_name):
            raise ValueError("Unsafe map name")

        match = dict(kind="demo", demo_path=str(demo_path), demo_sha256=demo_sha256, match_id=generate_match_id(demo_sha256),
                     map=map_name, game_patch_version=header.get("patch_version"), tick_rate=self.config["tick_rate"], config=dict(self.config))
        if requires_workshop_addon(header):
            return dict(match, prepared_path=None, total_clips=0, planned_clips=0, excluded_clips=0, duration_seconds=0.0,
                        unfiltered_duration_seconds=None, clip_ids=[], label_inputs_checked=False, status="flagged",
                        flags=["workshop_addon"], workshop_addons=header["addons"], rounds=[], excluded_rounds=[], metrics={})

        # Read shared events and observations, then calculate round boundaries once.
        demo = read_demo(parser, header)
        demo["demo_sha256"] = demo_sha256

        # Generate tables in memory and keep only complete rounds that pass the checks.
        if on_status is not None:
            on_status("Extracting clips and labels")
        tables = extract_match_tables(parser, demo, self.config)
        # Measure the original clip plan with the same death tail and round boundaries.
        unfiltered_duration = float((tables["clips"].end_tick - tables["clips"].start_tick).sum()) / self.config["tick_rate"]
        if on_status is not None:
            on_status("Checking rounds")
        checks = check_match(demo, tables, self.config, filename=filename)
        clips = checks["clips"]
        metadata = dict(
            tick_rate=self.config["tick_rate"],
            death_tail_seconds=self.config["death_tail_seconds"],
            demo_sha256=demo_sha256,
            match_id=match["match_id"],
            map=map_name,
            total_clips=len(clips),
            planned_clips=len(tables["clips"]),
            excluded_clips=len(tables["clips"]) - len(clips),
            distance_units="Source engine units; exact event tick; missing stays null",
        )

        # Keep rejection reasons with the processing result so a reviewer can show them.
        selected_rounds = set(clips.round_idx)
        excluded_rounds = [{"round_idx": row["round_idx"], "flags": row["flags"] or checks["flags"]} for row in checks["rounds"] if row["round_idx"] not in selected_rounds]
        starts = demo["events"]["round_start"].groupby("round").tick.max().sort_values()
        known_rounds = {row["round_idx"] for row in checks["rounds"]}
        freezes = demo["events"]["round_freeze_end"]
        for round_idx, start in enumerate(starts):
            if round_idx in known_rounds:
                continue
            stop = starts.iloc[round_idx + 1] if round_idx + 1 < len(starts) else float("inf")
            flags = ["missing_freeze_end"] if not freezes.tick.between(start, stop, inclusive="left").any() else ["no_live_round_interval"]
            excluded_rounds.append(dict(round_idx=round_idx, flags=flags))

        # Save the selected match once; the manifest writer only collects these summaries.
        match_path = None
        if len(clips):
            # Fill missing firearm reserves from Awpy before saving the state table.
            states = tables["states"]
            missing = states.ammo_reserve.isna() & states.active_weapon_id.isin(FIREARM_IDS)
            if missing.any():
                if on_status is not None:
                    on_status("Reading reserve ammo")
                tables["states"] = correct_ammo(demo_path, states, tables["player_ids"])

            if on_status is not None:
                on_status("Writing Parquet tables")
            match_path = write_match_tables(self.output, tables, checks, metadata)  # Writes clips.parquet, actions.parquet, states.parquet and events.parquet.

        return dict(
            match,
            prepared_path=str(match_path) if match_path is not None else None,
            total_clips=len(clips),
            planned_clips=metadata["planned_clips"],
            excluded_clips=metadata["excluded_clips"],
            duration_seconds=checks["label_qa"]["duration_seconds"],
            unfiltered_duration_seconds=unfiltered_duration,
            clip_ids=checks["label_qa"]["accepted"],
            label_inputs_checked=True,
            status="flagged" if checks["flags"] else "ok",
            flags=checks["flags"],
            rounds=checks["rounds"],
            excluded_rounds=excluded_rounds,
            metrics=checks["metrics"],
        )

    def write_manifest(self, results):
        """Write manifest.parquet from the match summaries returned by process()."""
        matches = {}
        for result in results:
            if result.get("status") == "error" or result["total_clips"] == 0:
                continue

            row = {name: result.get(name) for name in MANIFEST_SCHEMA.names}
            previous = matches.get(row["match_id"])
            if previous:
                if any(previous[name] != row[name] for name in ("demo_sha256", "map", "total_clips")):
                    raise ValueError("Conflicting match details for the same match_id")
                row = min((previous, row), key=lambda match: match["demo_path"])
            matches[row["match_id"]] = row

        rows = sorted(matches.values(), key=lambda match: match["match_id"])
        self.output.mkdir(parents=True, exist_ok=True)
        manifest_path = self.output / "manifest.parquet"
        temporary = manifest_path.with_suffix(".tmp.parquet")
        try:
            pq.write_table(pa.Table.from_pylist(rows, schema=MANIFEST_SCHEMA), temporary)
            temporary.replace(manifest_path)
        finally:
            temporary.unlink(missing_ok=True)
        return rows
