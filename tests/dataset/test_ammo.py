"""Keep ammo attached to the state table's players when Awpy sees extra identities."""

import pandas as pd
import pytest
from dataset.preprocessing import ammo


@pytest.mark.parametrize("steamids, expected", [([10, 20, 25, 30], [100, 200, 300]), ([10, 25, 30], [100, None, 300])])
def test_ammo_uses_recorded_player_ids(monkeypatch, steamids, expected):
    states = pd.DataFrame(dict(tick=[64, 64, 64], player_id=pd.Series([0, 1, 2], dtype="uint16"),
                               active_weapon_id=[4, 4, 4], ammo_clip=[20, 20, 20], ammo_reserve=pd.Series([None]*3, dtype="UInt16")))
    decoded = pd.DataFrame([dict(tick=64, steamid=steamid, weapon=4, ammo_clip=20, ammo_reserve=steamid*10) for steamid in steamids])
    monkeypatch.setattr(ammo, "read_awpy_ammo", lambda *args: decoded)
    result = ammo.correct_ammo("demo.dem", states, {"10": 0, "20": 1, "30": 2})
    assert result.ammo_reserve.astype(object).where(result.ammo_reserve.notna(), None).tolist() == expected
