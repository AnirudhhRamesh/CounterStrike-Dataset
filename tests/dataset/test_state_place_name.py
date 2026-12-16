"""Keep recorded place names in Parquet without changing numeric state arrays."""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dataset.labels.actions_states import PARSER_PROPERTIES, STATE_DTYPE, STATE_SCHEMA, generate_actions_table, generate_state_table
from dataset.utils import write_tables


def observations():
    data = pd.DataFrame({name: [0, 0, 0] for name in PARSER_PROPERTIES})
    data["tick"] = [100, 101, 102]
    data["player_id"] = 0
    data["round_idx"] = 0
    data["team_num"] = 2
    data["is_alive"] = True
    data["inventory_as_ids"] = [[7], [7], [7]]
    data["last_place_name"] = ["BombsiteA", "Middle", None]
    return data


def test_place_names_survive_state_generation_and_parquet(tmp_path):
    assert "last_place_name" in PARSER_PROPERTIES
    states = generate_state_table(observations())
    assert states.last_place_name.iloc[:2].tolist() == ["BombsiteA", "Middle"]
    assert pd.isna(states.last_place_name.iloc[2])
    field = STATE_SCHEMA.field("last_place_name")
    assert field.nullable and (pa.types.is_string(field.type) or pa.types.is_large_string(field.type))
    actions = generate_actions_table(observations())
    write_tables(tmp_path, actions, states, pd.DataFrame({"tick": pd.Series([], dtype="int64")}))
    restored = pq.read_table(tmp_path / "states.parquet").to_pandas()
    assert restored.last_place_name.iloc[:2].tolist() == ["BombsiteA", "Middle"]
    assert pd.isna(restored.last_place_name.iloc[2])
    assert "last_place_name" not in STATE_DTYPE.names


def test_missing_place_name_stays_null():
    states = generate_state_table(observations().drop(columns="last_place_name"))
    assert states.last_place_name.isna().all()
