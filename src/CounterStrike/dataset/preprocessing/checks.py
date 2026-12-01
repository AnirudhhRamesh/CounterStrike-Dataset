"""Check demo rounds and labels, then select complete passing rounds."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from dataset.labels.alignment import pack_clip_labels

# == Movement checks ==

def compute_round_metrics(data, start_tick, end_tick, tick_rate=64, sample_hz=4):
    """Measure player movement and keep short position traces for review."""
    data = data[(data.tick >= start_tick) & (data.tick < end_tick)]
    data = data[data.team_num.isin([2, 3]) & data.steamid.notna()].copy()
    data = data.sort_values(["steamid", "tick"])
    active = data[data.is_alive.eq(True)]

    duration = (end_tick - start_tick) / tick_rate
    horizon = min(20.0, duration)
    opening = active[active.tick < start_tick + horizon * tick_rate]

    # Compare each team’s opening movement with its starting positions.
    traces, displacements, speeds, progresses = [], [], [], {2: [], 3: []}
    spawns = opening.groupby("steamid").first()
    centers = {
        int(t): g[["X", "Y"]].median().to_numpy(float) for t, g in spawns.groupby("team_num")
    }

    for player, group in active.groupby("steamid"):
        group = group.dropna(subset=["X", "Y", "Z"])
        if group.empty:
            continue

        dt = group.tick.diff().to_numpy(float) / tick_rate
        xyz = group[["X", "Y", "Z"]].to_numpy(float)
        distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        valid = np.isclose(dt[1:], 1 / tick_rate)
        speeds.extend((distance[valid] / dt[1:][valid]).tolist())

        begin = group[group.tick < start_tick + horizon * tick_rate]
        side = int(group.team_num.iloc[0])
        if len(begin):
            xy = begin[["X", "Y"]].to_numpy(float)
            displacements.append(float(np.linalg.norm(xy - xy[0], axis=1).max()))
            if side in centers and 5 - side in centers:
                axis = centers[5 - side] - centers[side]
                separation = float(axis @ axis)
                if separation > 100**2:
                    progresses[side].append(float(((xy - xy[0]) @ axis / separation).max()))

        # Keep positions across the whole round, with their map coordinates and demo ticks.
        trace = group.iloc[:: max(1, round(tick_rate / sample_hz), len(group) // 120)]
        traces.append(
            dict(player=str(player), team=side, points=trace[["tick", "X", "Y"]].round(2).values.tolist(),)
        )

    return dict(
        duration_s=round(duration, 3),
        horizon_s=horizon,
        players=int(data.steamid.nunique()),
        max_active_players=int(active.groupby("tick").steamid.nunique().max())
        if len(active)
        else 0,
        median_displacement=float(np.median(displacements)) if displacements else 0.0,
        spawn_bound_fraction=float(np.mean(np.array(displacements) < 128))
        if displacements
        else 1.0,
        team_advance={str(t): float(np.median(v)) if v else None for t, v in progresses.items()},
        max_speed=max(speeds, default=0.0),
        discontinuities=int(np.sum(np.array(speeds) > 4000)),
        trajectories=traces,
    )


def flag_round_anomalies(rounds, *, min_round_seconds=10, max_round_seconds=180):
    """Flag unusual duration, player counts and movement compared with similar rounds."""
    for row in rounds:
        metrics = row["metrics"]
        flags = row.setdefault("flags", [])

        active_duration = metrics.get("active_duration_s", metrics["duration_s"])
        if active_duration < min_round_seconds:
            flags.append("round_too_short")

        if active_duration > max_round_seconds:
            flags.append("round_too_long")
        elif metrics["duration_s"] > max_round_seconds:
            flags.append("recording_too_long")

        if 0 < metrics["max_active_players"] < 10:
            flags.append("too_few_active_players")

        if metrics["players"] != 10:
            flags.append("round_player_count")

        if not metrics["max_active_players"]:
            flags.append("no_active_players")

        if metrics["discontinuities"]:
            flags.append("trajectory_discontinuity")

        if metrics["duration_s"] >= 5 and metrics["max_active_players"] >= 8:
            if metrics["spawn_bound_fraction"] >= 0.8:
                flags.append("trajectory_spawn_bound")

        # Compare movement only with equally long openings on the same map.
        peers = [
            r
            for r in rounds
            if r is not row
            and r["map"] == row["map"]
            and r["metrics"]["horizon_s"] == metrics["horizon_s"]
            and r["metrics"]["max_active_players"] == 10
        ]
        metrics["baseline_rounds"] = len(peers)
        if len(peers) >= 5 and metrics["horizon_s"] >= 20:
            values = np.array([p["metrics"]["median_displacement"] for p in peers])
            median = float(np.median(values))
            scale = max(100.0, float(np.median(abs(values - median))) * 1.4826)
            metrics["baseline_median_displacement"] = median
            metrics["low_movement_z"] = (median - metrics["median_displacement"]) / scale
            if metrics["low_movement_z"] > 6 and metrics["median_displacement"] < median * 0.6:
                flags.append("trajectory_low_movement")

            advances = list(metrics["team_advance"].values())

            # Both sides must remain near their own side; a single defensive hold is normal.
            if all(v is not None and v < 0.12 for v in advances):
                peer_advance = [
                    max(v for v in p["metrics"]["team_advance"].values() if v is not None)
                    for p in peers
                    if all(v is not None for v in p["metrics"]["team_advance"].values())
                ]
                if peer_advance and np.median(peer_advance) > 0.3:
                    flags.append("trajectory_side_locked")

        row["flags"] = sorted(set(flags))
        row["status"] = "flagged" if flags else "ok"

    return rounds


# == Label checks ==

def check_clip_labels(actions, state, clips):
    """Check every native label tick from the clip start through its end."""

    action_players = dict(tuple(actions.groupby("player_id")))
    state_players = dict(tuple(state.groupby("player_id")))
    accepted, rejected, indices = [], [], []
    for clip in clips.itertuples():
        key = f"r{clip.round_idx:03d}_p{clip.pov_idx:02d}"
        try:
            for name, table in (("actions", action_players[clip.player_id]), ("states", state_players[clip.player_id])):
                required = np.arange(clip.start_tick, clip.end_tick + 1)
                if table.tick.duplicated().any() or not np.isin(required, table.tick).all():
                    raise ValueError(f"Missing or duplicate {name} ticks")
            pack_clip_labels(
                action_players[clip.player_id], state_players[clip.player_id],
                player_id=clip.player_id, frame0_tick=int(clip.start_tick),
                frames=max(1, int(clip.end_tick - clip.start_tick)), frame_tick_stride=1,
            )
        except (ValueError, KeyError) as error:
            rejected.append(dict(clip_id=key, reason=str(error)))
        else:
            accepted.append(key)
            indices.append(clip.Index)
    selected = clips.loc[indices].reset_index(drop=True)
    duration = float((selected.end_tick - selected.start_tick).sum()) / 64
    qa = dict(accepted=accepted, rejected=rejected, duration_seconds=duration)
    return selected, qa


def flag_round_labels(clips, rounds, label_qa):
    """Flag rounds without ten player views or with a failed label check."""
    rejected = {row["clip_id"] for row in label_qa["rejected"]}
    for row in rounds:
        planned = clips[(clips.start_tick < row["end_tick"]) & (clips.round_end_tick > row["start_tick"])]
        if len(planned) != 10:
            row["flags"].append("round_player_count")

        if any(f"r{clip.round_idx:03d}_p{clip.pov_idx:02d}" in rejected for clip in planned.itertuples()):
            row["flags"].append("clip_label_failure")

        row["flags"] = sorted(set(row["flags"]))
        row["status"] = "flagged" if row["flags"] else "ok"


# == Clip selection ==

def clean_round_clips(clips, records, label_qa):
    """Keep all ten views only when their labels and round checks pass."""
    if clips.empty:
        return clips.copy()

    demo, rounds = records[0], records[1:]
    round_flags = {flag for row in rounds for flag in row["flags"]}
    if set(demo["flags"]) - round_flags:
        return clips.iloc[:0].copy()

    accepted = set(label_qa["accepted"])
    rejected = {row["clip_id"] for row in label_qa["rejected"]}
    selected = []
    for round_idx, group in clips.groupby("round_idx", sort=True):
        keys = [f"r{row.round_idx:03d}_p{row.pov_idx:02d}" for row in group.itertuples()]
        if any((key in accepted) == (key in rejected) for key in keys):
            raise ValueError("Each clip must have exactly one label-check result")

        checked = [row for row in rounds if row["round_idx"] == round_idx]
        if len(group) != 10 or len(checked) != 1 or checked[0]["flags"]:
            continue

        # Every clip must stay inside the interval that was checked for this round.
        interval = checked[0]
        if group.start_tick.lt(interval["start_tick"]).any() or group.round_end_tick.gt(interval["end_tick"]).any():
            continue

        if all(key in accepted for key in keys):
            selected.extend(group.index)
    return clips.loc[selected].reset_index(drop=True)


# == Match checks ==

def requires_workshop_addon(header):
    """Check whether the demo header lists an add-on needed for playback."""
    return bool(header.get("addons", "").strip())


SPLIT_FILENAME = re.compile(r"(?:^|[-_. ])(?:part|pt|p)[-_. ]?\d+\.dem(?:\.(?:zst|gz|bz2))?$", re.IGNORECASE)


def is_split_demo(filename):
    """Recognize a numbered map fragment by its original filename."""
    return SPLIT_FILENAME.search(Path(filename).name) is not None


def split_demo_mask(manifest):
    """Flag every file from the same HLTV match and map when any part was split."""
    fields = manifest[["archive_member", "hltv_match_id", "map"]]
    if fields.isna().any().any():
        raise ValueError("Missing source details for the split demo check")

    parts = fields.archive_member.map(is_split_demo)
    return parts.groupby([fields.hltv_match_id, fields["map"]]).transform("any")


def check_match(demo, tables, config, filename):
    """Check the shared demo data and select complete rounds for rendering."""
    data = tables["states"].rename(columns={
        "player_id": "steamid", "player_alive": "is_alive", "pos_x": "X", "pos_y": "Y", "pos_z": "Z",
    })
    events = demo["events"]
    ends = events["round_end"]
    disconnects = tables["events"].loc[tables["events"].event.eq("player_disconnect"), ["tick", "player_id"]]
    tick_rate, sample_hz = config["tick_rate"], config["sample_hz"]
    rounds = []
    for interval in demo["intervals"]:
        start, end = interval["start_tick"], interval["end_tick"]
        metrics = compute_round_metrics(data, start, end, tick_rate, sample_hz)
        metrics["active_duration_s"] = (interval["result_tick"] - start) / tick_rate
        flags = []
        # A player leaving after death does not interrupt their recorded alive sequence.
        clips = tables["clips"][tables["clips"].round_idx.eq(interval["round_idx"])]
        leaving = disconnects.merge(clips[["player_id", "start_tick", "end_tick", "death_tick"]], on="player_id")
        interrupted = leaving.tick.ge(leaving.start_tick) & leaving.tick.lt(leaving.end_tick)
        # A disconnect can cause a death at the same tick.
        interrupted &= leaving.death_tick.isna() | leaving.tick.le(leaving.death_tick)
        if interrupted.any():
            flags.append("player_disconnect")

        results = ends[ends.tick.between(start, end)]
        winners = results.get("winner", pd.Series(dtype="object")).astype(str).str.upper()
        if not winners.isin(("2", "3", "2.0", "3.0", "T", "CT", "TERRORIST", "COUNTERTERRORIST")).any():
            flags.append("missing_round_win")

        rounds.append(dict(kind="round", match_id=demo["demo_sha256"][:10], map=demo["header"]["map_name"], tick_rate=tick_rate,
                           sample_hz=sample_hz, metrics=metrics, flags=flags, **interval))

    flag_round_anomalies(rounds, min_round_seconds=config["min_round_seconds"], max_round_seconds=config["max_round_seconds"])
    _, label_qa = check_clip_labels(tables["actions"], tables["states"], tables["clips"])
    flag_round_labels(tables["clips"], rounds, label_qa)

    players = int(data.steamid.nunique())
    team_players = int(data[data.team_num.isin([2, 3])].steamid.nunique())
    flags = sorted({flag for row in rounds for flag in row["flags"]})
    if is_split_demo(filename):
        flags.append("split_demo")

    if team_players != 10:
        flags.extend(["more_than_10_players" if team_players > 10 else "fewer_than_10_players", "team_player_count"])

    if not label_qa["accepted"]:
        flags.append("no_renderable_clips")

    summary = dict(kind="demo", match_id=demo["demo_sha256"][:10], status="flagged" if flags else "ok", flags=flags)
    clips = clean_round_clips(tables["clips"], [summary, *rounds], label_qa)
    selected_ids = [f"r{row.round_idx:03d}_p{row.pov_idx:02d}" for row in clips.itertuples()]
    removed = set(label_qa["accepted"]) - set(selected_ids)
    label_qa["accepted"] = selected_ids
    reason = "split_demo" if "split_demo" in flags else "round failed processing checks"
    label_qa["rejected"].extend(dict(clip_id=key, reason=reason) for key in sorted(removed))
    label_qa["duration_seconds"] = float((clips.end_tick - clips.start_tick).sum()) / tick_rate
    return dict(clips=clips, rounds=rounds, flags=flags, label_qa=label_qa,
                metrics=dict(players=players, team_players=team_players, rounds=len(rounds),
                             flagged_rounds=sum(row["status"] == "flagged" for row in rounds)))
