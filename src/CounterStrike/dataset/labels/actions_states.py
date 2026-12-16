"""Generate action and state tables from the demo's player observations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa


@dataclass(frozen=True)
class Field:
    """Keep each label's array type and table column type together."""

    numpy_type: type | None = None
    parquet_type: str | type | None = None
    shape: tuple[int, ...] = ()


# Define how each label is stored in arrays and in Parquet tables.
# A missing type means that the label is stored only in the other format.
ACTION_FIELDS = {
    "tick": Field(np.uint32, "Int64"),
    "player_id": Field(None, "UInt16"),
    "round_idx": Field(None, "Int32"),
    "delta_pitch": Field(np.float32, "Float32"),
    "delta_yaw": Field(np.float32, "Float32"),
    "buttons": Field(np.uint16),
    "forward": Field(None, "boolean"),
    "back": Field(None, "boolean"),
    "left": Field(None, "boolean"),
    "right": Field(None, "boolean"),
    "jump": Field(None, "boolean"),
    "duck": Field(None, "boolean"),
    "walk": Field(None, "boolean"),
    "fire": Field(None, "boolean"),
    "rightclick": Field(None, "boolean"),
    "reload": Field(None, "boolean"),
    "inspect": Field(None, "boolean"),
    "use": Field(None, "boolean"),
    "weapon_select": Field(np.uint16, "UInt16"),
}

STATE_FIELDS = {
    "tick": Field(np.uint32, "Int64"),
    "player_id": Field(None, "UInt16"),
    "round_idx": Field(None, "Int32"),
    "pitch": Field(np.float32, "Float32"),
    "yaw": Field(np.float32, "Float32"),
    "pos_x": Field(np.float32, "Float32"),
    "pos_y": Field(np.float32, "Float32"),
    "pos_z": Field(np.float32, "Float32"),
    "last_place_name": Field(None, "string"),
    "vel_x": Field(np.float32, "Float32"),
    "vel_y": Field(np.float32, "Float32"),
    "vel_z": Field(np.float32, "Float32"),
    "grounded": Field(np.uint8, "boolean"),
    "duck_amount": Field(np.float32, "Float32"),
    "active_weapon_id": Field(np.uint16, "UInt16"),
    "inventory_ids": Field(np.uint16, object, (16,)),
    "is_scoped": Field(np.uint8, "boolean"),
    "zoom_level": Field(np.uint8, "UInt8"),
    "is_reloading": Field(np.uint8, "boolean"),
    "ammo_clip": Field(np.uint8, "UInt16"),
    "ammo_reserve": Field(np.uint16, "UInt16"),
    "player_alive": Field(np.uint8, "boolean"),
    "health": Field(np.uint8, "UInt16"),
    "armor_value": Field(np.uint8, "UInt16"),
    "has_helmet": Field(np.uint8, "boolean"),
    "has_defuser": Field(np.uint8, "boolean"),
    "has_bomb": Field(np.uint8, "boolean"),
    "balance": Field(np.uint16, "UInt32"),
    "flash_duration": Field(np.float32, "Float32"),
    "took_fire_damage": Field(np.uint8, "boolean"),
    "team_num": Field(np.uint8, "UInt8"),
    "t_score": Field(np.uint8, "UInt16"),
    "ct_score": Field(np.uint8, "UInt16"),
    "kills": Field(np.uint16, "UInt16"),
}


def _numpy_dtype(fields):
    """Define the fields stored in each NumPy record."""
    return np.dtype([
        (name, field.numpy_type, field.shape)
        for name, field in fields.items() if field.numpy_type is not None
    ])


def _parquet_schema(dtypes):
    """Define table columns, allowing inventories with different numbers of items."""
    table = pa.Table.from_pandas(
        pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in dtypes.items()}),
        preserve_index=False,
    )
    schema = table.schema.remove_metadata()
    if "inventory_ids" in dtypes:
        schema = schema.set(
            schema.get_field_index("inventory_ids"),
            pa.field("inventory_ids", pa.list_(pa.uint16())),
        )

    return schema


# Leave unknown numbers and true-or-false values empty in the saved table.
ACTIONS_DTYPES = {name: field.parquet_type for name, field in ACTION_FIELDS.items() if field.parquet_type is not None}
STATE_DTYPES = {name: field.parquet_type for name, field in STATE_FIELDS.items() if field.parquet_type is not None}
ACTIONS_DTYPE = _numpy_dtype(ACTION_FIELDS)
STATE_DTYPE = _numpy_dtype(STATE_FIELDS)
ACTIONS_SCHEMA = _parquet_schema(ACTIONS_DTYPES)
STATE_SCHEMA = _parquet_schema(STATE_DTYPES)


# Dictionary order sets each button's position in the saved action number.
# Each value gives the position used for that button in CS2's recorded commands.
BUTTONS = {
    "forward": 3, "back": 4, "left": 9, "right": 10, "jump": 1, "duck": 2, "walk": 16,
    "fire": 0, "rightclick": 11, "reload": 13, "inspect": 35, "use": 5,
}

# Read action inputs and player state together so both tables use the same demo ticks.
PARSER_PROPERTIES = [
    # Held buttons and brief presses recorded in player commands.
    "usercmd_buttonstate_1",
    "usercmd_buttons_pressed",
    "usercmd_subtick_moves",
    # Position, view direction, health, weapons and team scores.
    "is_alive",
    "pitch",
    "yaw",
    "X",
    "Y",
    "Z",
    "last_place_name",
    "health",
    "armor_value",
    "balance",
    "has_helmet",
    "has_defuser",
    "inventory_as_ids",
    "item_def_idx",
    "active_weapon_ammo",
    "team_num",
    "team_rounds_total",
    # Reading ticks in order lets the demo reader carry recorded commands forward.
    "total_ammo_left",
    "CCSPlayerPawn.m_fFlags",
    "duck_amount",
    "is_scoped",
    "is_in_reload",
    "zoom_lvl",
    "flash_duration",
]


def _previous_tick(data, values):
    """Get this player's previous value only when the two ticks are consecutive."""
    previous = values.groupby(data.player_id).shift()
    adjacent = data.groupby("player_id").tick.diff().eq(1)
    return previous.where(adjacent)


def compute_round_kills(state, deaths):
    """Count each player's enemy kills within each round."""
    # Count an enemy kill from the tick when it happens.
    # Do not count teammates, suicides or deaths caused by the map.
    counts = pd.Series(pd.NA, index=state.index, dtype="UInt16")
    counts.loc[state.round_idx.notna()] = 0
    deaths = deaths.dropna(subset=["round_idx", "attacker_id", "player_id"]).copy()
    deaths = deaths[deaths.attacker_id.ne(deaths.player_id)]
    if deaths.empty:
        return counts

    if deaths.duplicated(["tick", "player_id"]).any():
        raise ValueError("Duplicate victim death at the same tick")

    # Prefer the team just before death; use the event tick if that earlier state is missing.
    teams = state[["tick", "player_id", "team_num"]]
    for role in ("attacker", "player"):
        players = deaths[["tick", f"{role}_id"]].rename(columns={f"{role}_id": "player_id"})
        previous = players.assign(tick=players.tick - 1).merge(teams, on=["tick", "player_id"], how="left")
        current = players.merge(teams, on=["tick", "player_id"], how="left")
        deaths[f"{role}_team"] = previous.team_num.combine_first(current.team_num).to_numpy()

    if deaths[["attacker_team", "player_team"]].isna().any().any():
        raise ValueError("Missing team state for a player death")

    deaths = deaths[deaths.attacker_team.isin([2, 3]) & deaths.player_team.isin([2, 3]) & deaths.attacker_team.ne(deaths.player_team)]
    # Count enemy deaths up to and including each state tick, restarting every round.
    groups = state.groupby(["player_id", "round_idx"]).indices
    for (player_id, round_idx), kills in deaths.groupby(["attacker_id", "round_idx"]):
        indices = groups.get((player_id, round_idx))
        if indices is None:
            raise ValueError("Kill event has no matching player/round state")

        counts.iloc[indices] = np.searchsorted(np.sort(kills.tick.to_numpy()), state.tick.iloc[indices], side="right")

    return counts


# Build the per-tick action and state tables.
def _subtick_pressed_buttons(moves):
    """Collect button presses recorded within one tick."""
    if not isinstance(moves, (list, tuple, np.ndarray)):
        return pd.NA

    buttons = 0
    for move in moves:
        if move["pressed"]:
            buttons |= int(move["button"])
    return buttons


def generate_actions_table(data):
    """Create one row of player actions for each demo tick."""
    # Leave missing demo properties empty so they cannot look like observed input.
    data = data.reindex(columns=data.columns.union(PARSER_PROPERTIES, sort=False))
    out = data[["tick", "player_id", "round_idx"]].copy()

    # Compare only consecutive observations of the same player when measuring mouse movement.
    for name in ("pitch", "yaw"):
        value = pd.to_numeric(data[name], errors="coerce").astype("float64")
        delta = value - _previous_tick(data, value)
        if name == "yaw":
            delta = (delta + 180) % 360 - 180

        out[f"delta_{name}"] = delta

    # Include quick presses even when the button was released within the tick.
    command_buttons = pd.to_numeric(data["usercmd_buttonstate_1"], errors="coerce").astype("UInt64")
    command_presses = pd.to_numeric(data["usercmd_buttons_pressed"], errors="coerce").astype("UInt64")
    subtick_presses = data["usercmd_subtick_moves"].map(_subtick_pressed_buttons).astype("UInt64")
    for name, demo_bit in BUTTONS.items():
        mask = 1 << demo_bit
        held = ((command_buttons & mask) != 0).astype("boolean")
        pressed = ((command_presses & mask) != 0).astype("boolean")
        brief = ((subtick_presses & mask) != 0).astype("boolean")
        out[name] = held | pressed | brief

    # Record a weapon switch only when both ticks have a living player and a known weapon.
    item = data["item_def_idx"]
    alive = data["is_alive"].astype("boolean")
    item = item.mask(alive.eq(False) & item.isna(), 0)
    previous = _previous_tick(data, item)
    prev_alive = _previous_tick(data, alive)
    known = item.notna() & previous.notna() & alive.notna() & prev_alive.notna()
    out["weapon_select"] = item.where(item.ne(previous) & alive & prev_alive, 0).where(known)

    return out[list(ACTIONS_DTYPES)].astype(ACTIONS_DTYPES)


def generate_state_table(data, fire_damage=None, deaths=None):
    """Create one row of player state for each demo tick."""
    # Leave missing demo properties empty and copy the state actually recorded by the game.
    data = data.reindex(columns=data.columns.union(PARSER_PROPERTIES, sort=False))
    out = data[["tick", "player_id", "round_idx"]].copy()
    mapping = dict(
        pitch="pitch",
        yaw="yaw",
        last_place_name="last_place_name",
        duck_amount="duck_amount",
        active_weapon_id="item_def_idx",
        is_scoped="is_scoped",
        zoom_level="zoom_lvl",
        is_reloading="is_in_reload",
        ammo_clip="active_weapon_ammo",
        player_alive="is_alive",
        health="health",
        armor_value="armor_value",
        has_helmet="has_helmet",
        has_defuser="has_defuser",
        balance="balance",
        flash_duration="flash_duration",
        team_num="team_num",
    )
    for name, source in mapping.items():
        out[name] = data[source]

    # Convert position changes at 64 ticks per second into velocity.
    for axis, source in zip("xyz", ("X", "Y", "Z")):
        value = pd.to_numeric(data[source], errors="coerce").astype("float64")
        out[f"pos_{axis}"] = value
        out[f"vel_{axis}"] = (value - _previous_tick(data, value)) * 64

    flags = pd.to_numeric(data["CCSPlayerPawn.m_fFlags"], errors="coerce").astype("UInt64")
    out["grounded"] = ((flags & 1) != 0).astype("boolean")

    # Negative ammo counts are unknown. Fill a missing value only when death makes it certain.
    out["ammo_clip"] = out.ammo_clip.where(out.ammo_clip >= 0)
    out["ammo_reserve"] = pd.Series(pd.NA, index=data.index, dtype="UInt16")

    dead = out.player_alive.eq(False)
    for field, default in (("active_weapon_id", 0), ("zoom_level", 0), ("is_reloading", False)):
        out[field] = out[field].mask(dead & out[field].isna(), default)
    out["zoom_level"] = out.zoom_level.mask(out.is_scoped.eq(False) & out.zoom_level.isna(), 0)

    # Keep inventory IDs sorted, including repeated items such as two flashbangs.
    def inventory(items):
        """Sort the known inventory item IDs."""
        if not isinstance(items, (list, tuple, np.ndarray)):
            return None

        ids = sorted(int(i) for i in items)
        if any(i <= 0 or i > 65535 for i in ids):
            raise ValueError("Invalid native inventory ID")

        return ids

    out["inventory_ids"] = data["inventory_as_ids"].map(inventory)
    out["has_bomb"] = out.inventory_ids.map(lambda ids: None if ids is None else 49 in ids)

    # Fire damage is true only on the tick of a fire-damage event.
    out["took_fire_damage"] = pd.Series(pd.NA, index=data.index, dtype="boolean")
    if fire_damage is not None:
        out["took_fire_damage"] = False
        if not fire_damage.empty:
            events = set(zip(fire_damage.tick.astype(int), fire_damage.user_steamid.astype(str)))
            out["took_fire_damage"] = [
                (int(t), str(s)) in events for t, s in zip(data.tick, data.steamid)
            ]

    # Players on the same team should report the same score at each tick.
    for team, field in ((2, "t_score"), (3, "ct_score")):
        scores = data.loc[data.team_num == team].groupby("tick").team_rounds_total
        if (scores.nunique() > 1).any():
            raise ValueError(f"Inconsistent {field}")

        out[field] = data.tick.map(scores.first())

    # Use timestamped deaths rather than a demo summary that may already show the final total.
    out["kills"] = compute_round_kills(out, deaths) if deaths is not None else pd.NA

    return out[list(STATE_DTYPES)].astype(STATE_DTYPES)




def generate_tables(parser, identities, *, observations=None, events=None):
    """Generate action and state tables using anonymous player IDs."""
    # Read the demo once to get the observations used by both tables.
    identities = {str(steam): player for steam, player in identities.items()}
    data = parser.parse_ticks(PARSER_PROPERTIES) if observations is None else observations
    data = data.copy()

    data = data[data.steamid.astype(str).isin(identities)].copy()
    data["steamid"] = data.steamid.astype(str)
    data["player_id"] = data.steamid.map(identities)
    if data.duplicated(["tick", "player_id"]).any():
        raise ValueError("Duplicate player/tick snapshots")

    # Add empty rows for missing ticks instead of copying earlier movement or button values.
    dense = []
    for player_id, rows in data.groupby("player_id"):
        rows = rows.set_index("tick")
        rows = rows.reindex(range(int(rows.index.min()), int(rows.index.max()) + 1))
        rows.index.name = "tick"
        rows["player_id"] = player_id
        rows["steamid"] = next(s for s, p in identities.items() if p == player_id)
        dense.append(rows.reset_index())
    if not dense:
        raise ValueError("No player observations match the supplied identities")

    data = pd.concat(dense, ignore_index=True)
    data = data.sort_values(["player_id", "tick"]).reset_index(drop=True)

    # Assign ticks to rounds and use the same round numbers for damage and kill events.
    round_starts = parser.parse_event("round_start") if events is None else events["round_start"]
    starts = round_starts.groupby("round").tick.max().sort_values().to_numpy()
    rounds = np.searchsorted(starts, data.tick, side="right") - 1
    data["round_idx"] = pd.Series(rounds, dtype="Int32").where(rounds >= 0)

    # Read damage and death events for the fire-damage and enemy-kill labels.
    hurt = parser.parse_event("player_hurt") if events is None else events["player_hurt"]
    fire = (
        hurt[hurt.weapon.isin(["inferno", "molotov", "incgrenade"]) & (hurt.dmg_health > 0)]
        if isinstance(hurt, pd.DataFrame) and not hurt.empty
        else hurt
    )
    deaths = (parser.parse_event("player_death") if events is None else events["player_death"]).copy()
    for role, source in (("attacker", "attacker_steamid"), ("player", "user_steamid")):
        deaths[f"{role}_id"] = deaths[source].astype(str).map(identities)
    deaths["round_idx"] = np.searchsorted(starts, deaths.tick, side="right") - 1
    deaths["round_idx"] = deaths.round_idx.where(deaths.round_idx >= 0)

    return generate_actions_table(data), generate_state_table(data, fire_damage=fire, deaths=deaths)
