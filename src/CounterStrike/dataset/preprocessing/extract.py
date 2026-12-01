"""Read shared demo inputs, generate match tables and save selected clips."""

import json
import tempfile
from pathlib import Path

import pandas as pd

from dataset.labels.actions_states import PARSER_PROPERTIES, generate_tables
from dataset.labels.events import (
    GAME_PHASE,
    find_round_intervals,
    generate_events_table,
    match_end_boundaries,
    read_events,
)
from dataset.utils import (
    PREPARED_FILES,
    get_match_path,
    seconds_to_ticks,
    sha256,
    write_clip_plan,
    write_tables,
)

# == Demo reading ==


def read_demo(parser, header):
    """Read the events and player observations shared by extraction and checks."""
    events = read_events(parser)
    starts = events["round_start"].sort_values("tick")
    freezes = events["round_freeze_end"].sort_values("tick")
    ends = events["round_end"].sort_values("tick")
    match_ends = match_end_boundaries(parser, ends, events=events)
    phases = parser.parse_ticks([GAME_PHASE], ticks=ends.tick.tolist())
    last_tick = int(parser.parse_ticks([]).tick.max())
    intervals = find_round_intervals(starts, freezes, ends, events["round_officially_ended"], match_ends, phases, last_tick)
    if not intervals:
        raise ValueError("No live round intervals with freeze-end events")

    observations = parser.parse_ticks([*PARSER_PROPERTIES, "user_id"])
    return dict(header=header, events=events, intervals=intervals, observations=observations)


# == Clip and table generation ==


def get_active_player_ids(observations: pd.DataFrame, freeze_ticks) -> dict[str, int]:
    """Assign player IDs to T and CT participants seen at round freeze ends."""
    players = observations[observations.tick.isin(freeze_ticks) & observations.team_num.isin([2, 3])]
    steamids = players.steamid.dropna().astype(str)
    steamids = sorted(steamids[steamids.ne("0")].unique())
    return {steamid: index for index, steamid in enumerate(steamids)}


def plan_player_clips(intervals, deaths, snapshots, identities, config):
    """Plan each player's clip within the already calculated round boundaries."""
    # Use live freeze ends before short or flagged rounds are removed from the clip plan.
    live = snapshots[snapshots.tick.isin([r["start_tick"] for r in intervals]) & snapshots.team_num.isin([2, 3])]
    first = live.sort_values("tick").drop_duplicates("steamid")
    starting_sides = first.set_index("steamid").team_num.map({2: "T", 3: "CT"})

    rows = []
    for interval in intervals:
        start, end = interval["start_tick"], interval["end_tick"]
        for steam_id, player_id in identities.items():
            player = live[(live.tick == start) & live.steamid.eq(steam_id)]
            if len(player) != 1 or not player.iloc[0].is_alive == True:  # noqa: E712
                continue

            killed = deaths[
                deaths.tick.between(start, end) & deaths.user_steamid.astype(str).eq(steam_id)
            ]
            death = int(killed.tick.min()) if len(killed) else None
            clip_end = min(death + seconds_to_ticks(config["death_tail_seconds"], config["tick_rate"]), end) if death is not None else end
            if start < 352 or clip_end <= start:
                continue

            rows.append(
                dict(
                    round_idx=interval["round_idx"],
                    pov_idx=player_id,
                    player_id=player_id,
                    player_slot=int(player.iloc[0].user_id) + 1,
                    team_side="T" if player.iloc[0].team_num == 2 else "CT",
                    starting_side=starting_sides.at[steam_id],
                    start_tick=start,
                    end_tick=clip_end,
                    round_end_tick=end,
                    death_tick=death,
                )
            )
    columns = [
        "round_idx",
        "pov_idx",
        "player_id",
        "player_slot",
        "team_side",
        "starting_side",
        "start_tick",
        "end_tick",
        "round_end_tick",
        "death_tick",
    ]
    result = pd.DataFrame(rows, columns=columns)
    for column in columns:
        if column not in ("team_side", "starting_side"):
            result[column] = result[column].astype("Int64")
    result["team_side"] = result.team_side.astype("string")
    result["starting_side"] = result.starting_side.astype("string")
    return result


def extract_match_tables(parser, demo, config):
    """Generate anonymous label tables and player clips from the shared inputs."""
    data = demo["observations"]
    data = data[data.steamid.notna() & data.steamid.ne(0)].copy()
    data["steamid"] = data.steamid.astype(str)
    freezes = demo["events"]["round_freeze_end"]
    snapshots = data[data.tick.isin(freezes.tick)]
    active_players = get_active_player_ids(data, freezes.tick)
    others = sorted(set(data.steamid) - set(active_players))
    identities = {**active_players, **{steam_id: len(active_players) + index for index, steam_id in enumerate(others)}}

    clips = plan_player_clips(demo["intervals"], demo["events"]["player_death"], snapshots,
                              active_players, config)
    actions, states = generate_tables(parser, identities, observations=data, events=demo["events"])
    events = generate_events_table(parser, states, identities, rounds=set(clips.round_idx), events=demo["events"])
    return dict(actions=actions, states=states, events=events, clips=clips, player_ids=identities)


# == Match file writing ==


def write_match_tables(output, tables, checks, metadata):
    """Write the checked clip plan and labels once, with their match metadata."""
    clips = checks["clips"]
    target = Path(output) / "dataset/clips" / get_match_path(metadata["map"], metadata["match_id"])
    metadata_path = target / "preparation.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text())["demo_sha256"] != metadata["demo_sha256"]:
        raise ValueError(f"Match directory belongs to a different demo: {target}")

    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tables-", dir=target) as temporary:
        staging = Path(temporary)
        events = tables["events"][tables["events"].round_idx.isin(clips.round_idx)]
        # Calculate movement before removing the unused beginning and end of the demo.
        # Keep adjacent ticks and inter-round context for exact frame alignment.
        actions, states = tables["actions"], tables["states"]
        keep = actions.tick.between(clips.start_tick.min() - 1, clips.end_tick.max() + 2)
        write_tables(staging, actions.loc[keep].reset_index(drop=True), states.loc[keep].reset_index(drop=True), events)
        (staging / "label_qa.json").write_text(json.dumps(checks["label_qa"], indent=2) + "\n")
        metadata = dict(metadata, files={name: sha256(staging / name) for name in ("actions.parquet", "states.parquet", "events.parquet", "label_qa.json")})
        write_clip_plan(staging / "clips.parquet", clips, metadata, checks["label_qa"])
        metadata["files"]["clips.parquet"] = sha256(staging / "clips.parquet")
        (staging / "preparation.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for name in (*PREPARED_FILES, "preparation.json"):
            (staging / name).replace(target / name)
    return target
