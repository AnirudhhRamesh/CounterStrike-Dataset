"""Keep camera annotations aligned with preprocessing when extra connections appear."""

from types import SimpleNamespace

import pandas as pd
import pytest

from dataset.annotations.masks import visibility
from dataset.preprocessing.extract import get_active_player_ids, plan_player_clips


def observations():
    participants = [str(100 + i) for i in range(10)]
    return pd.DataFrame({
        "tick": [64] * 12 + [20],
        "steamid": participants[::-1] + ["50", None, "60"],
        "team_num": [2] * 5 + [3] * 5 + [0, 2, 2],
    })


def mock_sources(monkeypatch, snapshots, offsets):
    parser = SimpleNamespace(parse_event=lambda _: pd.DataFrame({"tick": [64]}),
                             parse_ticks=lambda *args, **kwargs: snapshots)
    monkeypatch.setattr(visibility, "DemoParser", lambda _: parser)
    monkeypatch.setattr(visibility, "Demo", lambda _: SimpleNamespace(
        ticks=lambda **kwargs: SimpleNamespace(to_pandas=lambda: offsets.copy())))


def test_roster_ignores_unassigned_connections_and_non_round_players():
    assert get_active_player_ids(observations(), [64]) == {str(100 + i): i for i in range(10)}


def test_starting_sides_survive_a_skipped_opening_round_and_halftime():
    opening = observations().query("tick == 64 and team_num in [2, 3]").dropna().assign(is_alive=True, user_id=range(10))
    swapped = opening.assign(tick=2000, team_num=5 - opening.team_num)
    snapshots = pd.concat([swapped, opening.assign(tick=1000), opening, swapped.assign(tick=32)])
    intervals = [dict(round_idx=i, start_tick=tick, end_tick=tick + 100) for i, tick in enumerate([64, 1000, 2000])]
    identities = get_active_player_ids(opening, [64])
    deaths = pd.DataFrame(columns=["tick", "user_steamid"])
    clips = plan_player_clips(intervals, deaths, snapshots, identities, {})

    first, second = [group.set_index("pov_idx") for _, group in clips.groupby("round_idx")]
    assert first.team_side.equals(first.starting_side)
    assert second.starting_side.equals(first.starting_side)
    assert (second.team_side != second.starting_side).all()
    # The opening freeze still establishes the sides if only the swapped round produces clips.
    only_late = plan_player_clips([intervals[0], intervals[2]], deaths, snapshots, identities, {})
    assert only_late.set_index("pov_idx").starting_side.equals(first.starting_side)


def test_camera_keeps_post_death_rows_without_shifting_player_ids(monkeypatch):
    ids = [str(100 + i) for i in range(10)]
    offsets = pd.DataFrame({
        "tick": [64] * 11 + [128],
        "steamid": ["50"] + ids + ["100"],
        "m_vecViewOffset.m_vecX": [0] * 12,
        "m_vecViewOffset.m_vecY": [0] * 12,
        "m_vecViewOffset.m_vecZ": [99] + list(range(10)) + [0],
    })
    mock_sources(monkeypatch, observations(), offsets)
    result = visibility.read_eye_offsets("demo.dem")
    assert result[result.tick.eq(64)].player_id.tolist() == list(range(10))
    assert result[result.tick.eq(64)].eye_offset_z.tolist() == list(range(10))
    assert result[result.tick.eq(128)].player_id.tolist() == [0]
    assert list(result.columns) == ["tick", "player_id", "eye_offset_x", "eye_offset_y", "eye_offset_z"]


def test_camera_still_rejects_missing_match_participant(monkeypatch):
    offsets = pd.DataFrame({
        "tick": [64] * 9,
        "steamid": [str(100 + i) for i in range(9)],
        **{f"m_vecViewOffset.m_vec{axis}": [0] * 9 for axis in "XYZ"},
    })
    mock_sources(monkeypatch, observations(), offsets)
    with pytest.raises(ValueError, match=r"missing player IDs: \[9\]"):
        visibility.read_eye_offsets("demo.dem")
