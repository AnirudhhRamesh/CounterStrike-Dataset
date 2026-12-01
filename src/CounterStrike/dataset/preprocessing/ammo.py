"""Read reserve ammo with Awpy and match it to the player-state table."""

import pandas as pd
import polars as pl
from awpy import Demo

FIREARM_IDS = {1, 2, 3, 4, 7, 8, 9, 10, 11, 13, 14, 16, 17, 19, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35, 36, 38, 39, 40, 60, 61, 63, 64}


def read_awpy_ammo(demo_path, ticks):
    """Read each player's active weapon and reserve ammo through Awpy's Python API."""
    demo = Demo(str(demo_path))
    handle = "m_pWeaponServices.m_hActiveWeapon"
    weapon_id = "m_AttributeManager.m_Item.m_iItemDefinitionIndex"
    reserve = "m_pReserveAmmo.0000"
    players = demo.ticks([handle, "m_iTeamNum"], players_only=True)
    players = players.filter(pl.col("tick").is_in(ticks) & pl.col("m_iTeamNum").is_in([2, 3])
                             & pl.col("steamid").is_not_null() & pl.col("steamid").ne(0))
    # A handle identifies both an entity slot and its reuse number; match both.
    players = players.with_columns((pl.col(handle) % 16384).alias("entity_id"),
                                   (pl.col(handle) // 16384).cast(pl.UInt32).alias("entity_serial"))
    players = players.select("tick", "steamid", "entity_id", "entity_serial").unique(["tick", "steamid"], keep="last")

    weapons = demo.ticks([weapon_id, "m_iClip1", reserve], players_only=False)
    weapons = weapons.filter(pl.col("tick").is_in(ticks) & pl.col(weapon_id).is_not_null())
    weapons = weapons.select("tick", "entity_id", "entity_serial", (pl.col(weapon_id) % 65536).alias("weapon"),
                             pl.col("m_iClip1").alias("ammo_clip"), pl.col(reserve).alias("ammo_reserve"))
    weapons = weapons.unique(["tick", "entity_id", "entity_serial"], keep="last")
    decoded = players.join(weapons, on=["tick", "entity_id", "entity_serial"], how="left", validate="m:1")
    return decoded.select("tick", "steamid", "weapon", "ammo_clip", "ammo_reserve").to_pandas()


def correct_ammo(demo_path, states, player_ids):
    """Fill missing reserve ammo where Awpy agrees on the player, tick, weapon and loaded ammo."""
    rows = read_awpy_ammo(str(demo_path), states.tick.unique().tolist())
    decoded = pd.DataFrame(rows, columns=["tick", "steamid", "weapon", "ammo_clip", "ammo_reserve"])
    # Use the state table's player IDs; extra identities from Awpy must not change them.
    decoded["player_id"] = decoded.steamid.astype(str).map(player_ids)
    decoded = decoded[decoded.player_id.isin(states.player_id.unique())].copy()
    decoded["player_id"] = decoded.player_id.astype(states.player_id.dtype)
    decoded = decoded.drop_duplicates(["tick", "player_id"], keep="last")
    corrected = states[["tick", "player_id", "active_weapon_id", "ammo_clip"]].merge(
        decoded[["tick", "player_id", "weapon", "ammo_clip", "ammo_reserve"]],
        on=["tick", "player_id"], how="left", suffixes=("", "_decoded"), validate="one_to_one",
    )
    valid = corrected.ammo_reserve.notna() & corrected.active_weapon_id.isin(FIREARM_IDS)
    valid &= corrected.active_weapon_id.eq(corrected.weapon) & corrected.ammo_clip.eq(corrected.ammo_clip_decoded)
    valid &= corrected.ammo_reserve.between(0, 65535)
    if not valid.any():
        raise ValueError("No reserve-ammo rows matched the recorded player, weapon and loaded ammo")

    corrected["ammo_reserve"] = corrected.ammo_reserve.where(valid).astype("UInt16")
    result = states.copy()
    result["ammo_reserve"] = states.ammo_reserve.reset_index(drop=True).astype("UInt16").combine_first(corrected.ammo_reserve).array
    return result
