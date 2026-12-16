"""Find safe round boundaries and export events with anonymous player IDs."""

from pathlib import Path

import numpy as np
import pandas as pd
from demoparser2 import DemoParser

# Events saved in the match event table.
EVENT_NAMES = (
    "weapon_fire", "player_hurt", "player_death", "player_disconnect",
    "bomb_pickup", "bomb_dropped", "bomb_beginplant", "bomb_abortplant", "bomb_planted",
    "bomb_begindefuse", "bomb_abortdefuse", "bomb_defused", "bomb_exploded",
    "grenade_thrown", "hegrenade_detonate", "flashbang_detonate", "player_blind",
    "smokegrenade_detonate", "smokegrenade_expired", "inferno_startburn", "inferno_expire",
    "decoy_started", "decoy_detonate",
    "round_start", "round_freeze_end", "round_end", "round_officially_ended", "cs_win_panel_match",
)

# Use the same numeric weapon IDs as the active weapon and inventory state columns.
WEAPON_IDS = {
    "deagle": 1, "elite": 2, "fiveseven": 3, "glock": 4, "ak47": 7, "aug": 8,
    "awp": 9, "famas": 10, "g3sg1": 11, "galilar": 13, "m249": 14, "m4a1": 16,
    "mac10": 17, "p90": 19, "mp5sd": 23, "ump45": 24, "xm1014": 25, "bizon": 26,
    "mag7": 27, "negev": 28, "sawedoff": 29, "tec9": 30, "taser": 31,
    "hkp2000": 32, "mp7": 33, "mp9": 34, "nova": 35, "p250": 36,
    "scar20": 38, "sg556": 39, "ssg08": 40, "knife": 42, "flashbang": 43,
    "hegrenade": 44, "smokegrenade": 45, "molotov": 46, "decoy": 47,
    "incgrenade": 48, "c4": 49, "knife_t": 59, "m4a1_silencer": 60,
    "usp_silencer": 61, "cz75a": 63, "revolver": 64, "bayonet": 500,
    "knife_css": 503, "knife_flip": 505, "knife_gut": 506, "knife_karambit": 507,
    "knife_m9_bayonet": 508, "knife_tactical": 509, "knife_falchion": 512,
    "knife_survival_bowie": 514, "knife_butterfly": 515, "knife_push": 516,
    "knife_cord": 517, "knife_canis": 518, "knife_ursus": 519,
    "knife_gypsy_jackknife": 520, "knife_outdoor": 521, "knife_stiletto": 522,
    "knife_widowmaker": 523, "knife_skeleton": 525, "knife_kukri": 526,
}

EVENT_DTYPES = {
    "tick": "Int64", "round_idx": "Int32", "event": "string",
    "player_id": "UInt16", "attacker_id": "UInt16", "assister_id": "UInt16",
    "weapon_id": "UInt16", "headshot": "boolean",
    "attacker_in_air": "boolean", "player_in_air": "boolean", "noscope": "boolean",
    "through_smoke": "boolean", "attacker_blind": "boolean", "penetrated": "Int32",
    "dmg_health": "Int32", "dmg_armor": "Int32", "hitgroup": "string",
    **{f"{role}_{axis}": "Float32" for role in ("player", "attacker", "event") for axis in "xyz"},
    "distance_units": "Float64", "entity_id": "Int32", "site": "string",
    "has_defuser": "boolean", "blind_duration": "Float32", "winner": "string", "reason": "string",
}

GAME_PHASE = "CCSGameRulesProxy.CCSGameRules.m_gamePhase"


def round_win_delay(ends, official_ends, phases):
    """Measure this demo's usual delay from the winner announcement to the next round."""
    # Match each announcement to the next official round transition.
    phase = phases.drop_duplicates("tick").set_index("tick")[GAME_PHASE]
    decisions = ends.sort_values("tick").drop_duplicates("tick")
    if "reason" in decisions:
        decisions = decisions[decisions.reason.notna()]

    ticks = decisions.tick.to_numpy(dtype=np.int64)
    transitions = np.sort(official_ends.tick.to_numpy(dtype=np.int64))
    indices = np.searchsorted(transitions, ticks, side="right")
    valid = indices < len(transitions)
    ticks, indices = ticks[valid], indices[valid]
    delays = pd.Series(transitions[indices] - ticks)
    # Exclude halftime and match end, then use the most common delay.
    # Demos can have different delays, such as five or seven seconds.
    normal = delays[phase.reindex(ticks).isin([1, 2, 3]).to_numpy()]
    return None if normal.empty else int(normal.mode().iloc[0])

def halftime_boundaries(ends, official_ends, phases):
    """Find where halftime footage should stop before the long pause begins."""
    phase = phases.drop_duplicates("tick").set_index("tick")[GAME_PHASE]
    decisions = ends.sort_values("tick").drop_duplicates("tick")
    if "reason" in decisions:
        decisions = decisions[decisions.reason.notna()]

    ticks = decisions.tick.to_numpy(dtype=np.int64)
    transitions = np.sort(official_ends.tick.to_numpy(dtype=np.int64))
    indices = np.searchsorted(transitions, ticks, side="right")
    valid = indices < len(transitions)
    ticks, indices = ticks[valid], indices[valid]
    values = phase.reindex(ticks)

    # Phase 4 marks halftime, when the next round starts after a longer pause.
    halftime = values.eq(4).to_numpy()
    if not halftime.any():
        return {}

    # Measure this demo’s usual post-win delay from rounds outside halftime and match end.
    delay = round_win_delay(ends, official_ends, phases)
    if delay is None:
        raise ValueError("No normal round transition available to determine halftime trim")

    return {int(tick): int(min(tick + delay, transitions[index])) for tick, index in zip(ticks[halftime], indices[halftime])}


def match_end_boundaries(parser, ends, events=None):
    """Read victory ticks, using the round decision when only an intermission is recorded."""
    victory = pd.DataFrame(parser.parse_event("cs_win_panel_match") if events is None else events["cs_win_panel_match"], columns=["tick"])
    if not victory.empty:
        return victory

    intermissions = pd.DataFrame(parser.parse_event("cs_intermission") if events is None else events["cs_intermission"], columns=["tick"])
    # The intermission can be recorded one tick after the final result.
    decisions = []
    for tick in intermissions.tick:
        preceding = ends.loc[ends.tick.le(tick), "tick"]
        if not preceding.empty and tick - preceding.max() <= 1:
            decisions.append(int(preceding.max()))
    return pd.DataFrame(sorted(set(decisions)), columns=["tick"])


def find_round_intervals(starts, freezes, ends, official_ends, match_ends, phases, last_tick):
    """Find live starts and safe ends for the latest attempt of each round."""
    raw_start_ticks = np.sort(starts.tick.unique())
    starts = starts.groupby("round", as_index=False).tick.max().sort_values("tick")
    indices = {row.round: index for index, row in enumerate(starts.itertuples())}
    transitions = pd.concat([official_ends, match_ends], ignore_index=True).sort_values("tick")
    halftime = halftime_boundaries(ends, official_ends, phases)
    win_delay = round_win_delay(ends, official_ends, phases)
    phase_by_tick = phases.drop_duplicates("tick").set_index("tick")[GAME_PHASE]
    intervals = []
    for row in starts.itertuples():
        # A discarded restart still ends the preceding attempt.
        following = raw_start_ticks[raw_start_ticks > row.tick]
        stop = int(following[0]) if len(following) else last_tick - 2
        live = freezes[(freezes.tick >= row.tick) & (freezes.tick < stop)]
        results = ends[(ends.tick >= row.tick) & (ends.tick < stop)]
        if live.empty or results.empty:
            continue

        start = int(live.iloc[-1].tick)
        first_boundary = transitions[(transitions.tick > start) & (transitions.tick <= stop)]
        if not first_boundary.empty:
            results = results[results.tick <= int(first_boundary.iloc[0].tick)]
            if results.empty:
                continue

        result_tick = int(results.iloc[-1].tick)
        boundary = transitions[(transitions.tick >= result_tick) & (transitions.tick <= stop)]

        # If the transition is missing, use the usual delay measured in this demo.
        # Stop at the next round or the last usable demo tick, whichever comes first.
        end = int(boundary.iloc[0].tick) if not boundary.empty else min(result_tick + (win_delay or 0), stop)
        end = min(end, halftime.get(result_tick, end))

        # Without a recorded victory boundary, stop at the final round decision.
        victory = match_ends[match_ends.tick.between(result_tick, stop)]
        if phase_by_tick.get(result_tick) == 5 and victory.empty:
            end = min(end, result_tick)

        if end > start:
            intervals.append(dict(round_idx=indices[row.round], start_tick=start, end_tick=end, result_tick=result_tick))
    return intervals


def get_round_intervals(demo_path):
    """Read the latest round attempts and stop before halftime pauses or victory screens."""
    parser = DemoParser(str(Path(demo_path).resolve()))
    starts = parser.parse_event("round_start").sort_values("tick")
    freezes = parser.parse_event("round_freeze_end").sort_values("tick")

    ends = parser.parse_event("round_end").sort_values("tick")
    official_ends = parser.parse_event("round_officially_ended")

    match_ends = match_end_boundaries(parser, ends)
    phases = parser.parse_ticks([GAME_PHASE], ticks=ends.tick.tolist())
    last_tick = int(parser.parse_ticks([]).tick.max())
    intervals = find_round_intervals(starts, freezes, ends, official_ends, match_ends, phases, last_tick)
    if not intervals:
        raise ValueError("No live round intervals with freeze-end events")

    return intervals


def bombsite_names(events):
    """Find this demo’s bombsite names from the planter’s location when planting."""

    # Numeric bombsite IDs can differ between demos, so rebuild the mapping for each match.
    sites = {}
    for name, data in events.items():
        if name != "bomb_planted" or "site" not in data or "user_last_place_name" not in data:
            continue

        for site, place in zip(data.site, data.user_last_place_name):
            label = {"BombsiteA": "BombsiteA", "BombsiteB": "BombsiteB"}.get(place)
            if pd.isna(site) or label is None:
                continue

            site = int(site)
            if site in sites and sites[site] != label:
                raise ValueError(f"Conflicting bombsite labels for entity {site}")

            sites[site] = label
    return sites



def read_events(parser):
    """Read the events shared by clip planning, label generation and round checks."""
    available = set(parser.list_game_events())
    names = [name for name in EVENT_NAMES if name in available or name in ("round_start", "round_end")]
    parsed = dict(parser.parse_events(names, player=["last_place_name"]))
    events = {name: parsed[name] for name in names if name in parsed}
    required = ("round_freeze_end", "round_officially_ended", "cs_win_panel_match", "cs_intermission",
                "player_disconnect", "player_death", "player_hurt", "weapon_fire")
    for name in required:
        if name not in events:
            events[name] = parser.parse_event(name)

    for name, table in events.items():
        table = pd.DataFrame(table)
        if "tick" not in table:
            table["tick"] = pd.Series(dtype="int64")
        events[name] = table
    return events

def generate_events_table(parser, state, identities, rounds=None, *, events=None):
    """Save events from selected rounds, keeping unavailable details empty."""
    identities = {str(steam): player for steam, player in identities.items()}
    if events is None:
        events = read_events(parser)
    names = [name for name in events if name in EVENT_NAMES]

    starts = events.get("round_start", pd.DataFrame(columns=["tick", "round"]))
    starts = starts.sort_values("tick").drop_duplicates("tick")
    latest = starts.groupby("round", as_index=False).tick.max().sort_values("tick")
    round_by_start = {int(tick): index for index, tick in enumerate(latest.tick)}
    start_ticks = starts.tick.to_numpy(dtype=np.int64)
    keep = set(state.round_idx.dropna().astype(int)) if rounds is None else set(rounds)
    sites = bombsite_names(events)
    snapshots = state.set_index(["tick", "player_id"])
    frames = []

    for name in names:
        raw = events.get(name)
        if raw is None or raw.empty or not len(start_ticks):
            continue

        raw = raw.reset_index(drop=True)
        side = "left" if name == "round_officially_ended" else "right"
        attempt = np.searchsorted(start_ticks, raw.tick, side=side) - 1
        indices = pd.Series([round_by_start.get(int(start_ticks[i])) if i >= 0 else None for i in attempt], dtype="Int32")
        selected = indices.isin(keep)
        raw = raw.loc[selected].reset_index(drop=True)
        if raw.empty:
            continue

        frame = pd.DataFrame({"tick": raw.tick, "round_idx": indices[selected].reset_index(drop=True), "event": name})

        for role, source in (
            ("player", "user_steamid"), ("attacker", "attacker_steamid"), ("assister", "assister_steamid"),
        ):
            values = raw.get(source, pd.Series(pd.NA, index=raw.index, dtype="string"))
            if name == "player_disconnect" and role == "player" and "xuid" in raw:
                values = values.astype("string").replace(["0", "0.0"], pd.NA).fillna(raw.xuid.astype("string"))

            frame[f"{role}_id"] = values.astype("string").map(identities).astype("UInt16")

        for column in (
            "weapon", "headshot", "dmg_health", "dmg_armor", "hitgroup",
            "blind_duration", "winner", "reason", "noscope", "penetrated",
        ):
            frame[column] = raw[column] if column in raw else pd.NA
        frame["weapon"] = frame.weapon.astype("string").str.removeprefix("weapon_").replace("", pd.NA)
        frame["weapon_id"] = frame.weapon.map(WEAPON_IDS).astype("UInt16")
        frame["through_smoke"] = raw["thrusmoke"] if "thrusmoke" in raw else pd.NA
        frame["attacker_blind"] = raw["attackerblind"] if "attackerblind" in raw else pd.NA
        frame["entity_id"] = raw["entityid"] if "entityid" in raw else pd.NA
        frame["site"] = raw.site.map(sites) if "site" in raw else pd.NA
        frame["has_defuser"] = raw["haskit"] if "haskit" in raw else pd.NA

        for role in ("player", "attacker"):
            keys = pd.MultiIndex.from_arrays([raw.tick, frame[f"{role}_id"]])
            observed = snapshots.reindex(keys)
            for axis in "xyz":
                frame[f"{role}_{axis}"] = observed[f"pos_{axis}"].to_numpy()
            airborne = (
                ~observed.grounded.astype("boolean")
                if "grounded" in observed
                else pd.Series(pd.NA, index=keys, dtype="boolean")
            )
            frame[f"{role}_in_air"] = airborne.to_numpy()
        if "attackerinair" in raw:
            frame["attacker_in_air"] = raw.attackerinair.astype("boolean").combine_first(frame.attacker_in_air.astype("boolean"))

        for axis in "xyz":
            frame[f"event_{axis}"] = raw[axis] if axis in raw else pd.NA
        delta = np.column_stack([
            pd.to_numeric(frame[f"attacker_{axis}"]) - pd.to_numeric(frame[f"player_{axis}"])
            for axis in "xyz"
        ]).astype(float)
        frame["distance_units"] = np.linalg.norm(delta, axis=1)
        frames.append(frame.astype(EVENT_DTYPES))

    if not frames:
        return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in EVENT_DTYPES.items()})

    return pd.concat(frames, ignore_index=True)[list(EVENT_DTYPES)].sort_values("tick", kind="stable").reset_index(drop=True)
