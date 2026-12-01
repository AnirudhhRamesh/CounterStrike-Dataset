"""Match action and state labels to captured video frames."""

import numpy as np
import pandas as pd

from dataset.labels.actions_states import ACTIONS_DTYPE, BUTTONS, STATE_DTYPE


def pack_clip_labels(actions, state, *, player_id, frame0_tick, frames, frame_tick_stride=2):
    """Create the action and state arrays for the captured frames of one clip."""
    if type(frame_tick_stride) is not int or frame_tick_stride < 1 or 64 % frame_tick_stride:
        raise ValueError("frame_tick_stride must be a positive divisor of 64")

    if type(frames) is not int or frames < 1:
        raise ValueError("frames must be positive")

    # Keep state at each frame tick. Combine buttons and mouse movement over
    # the demo ticks covered by that frame, clearing inputs after death.
    ticks = frame0_tick + np.arange(frames, dtype=np.int64) * frame_tick_stride
    tables = []
    for table in (actions, state):
        mask = (table["player_id"] == player_id) & (
            (table["tick"] >= frame0_tick - 1)
            & (table["tick"] <= ticks[-1] + frame_tick_stride)
        )
        tables.append(table.loc[mask].set_index("tick"))
    actions, state = tables
    controls = actions.reindex((ticks[:, None] + np.arange(1, frame_tick_stride + 1)).ravel())
    alive = state.player_alive.reindex(controls.index)
    if alive.isna().any():
        raise ValueError("Missing alive state in clip action interval")

    # Store the 12 button states in one number using the order defined in BUTTONS.
    # A button is pressed when any tick in the frame interval has it pressed.
    packed_actions = np.zeros(frames, dtype=ACTIONS_DTYPE)
    packed_state = np.zeros(frames, dtype=STATE_DTYPE)
    packed_actions["tick"] = packed_state["tick"] = ticks
    for bit, name in enumerate(BUTTONS):
        values = controls[name].astype("boolean")
        values = values.mask(alive.eq(False), False)
        pairs = values.fillna(False).to_numpy(dtype=bool).reshape(frames, frame_tick_stride)
        known = values.notna().to_numpy().reshape(frames, frame_tick_stride)
        if not (known.all(axis=1) | pairs.any(axis=1)).all():
            raise ValueError(f"Missing {name} input in clip")

        packed_actions["buttons"] |= pairs.any(axis=1).astype(np.uint16) << bit
    for name in ("delta_pitch", "delta_yaw"):
        values = controls[name].mask(alive.eq(False), 0).to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Missing {name} input in clip")

        packed_actions[name] = values.reshape(frames, frame_tick_stride).sum(axis=1)

    # A weapon switch is the change from this frame's weapon to the next frame's weapon.
    start, end = state.reindex(ticks), state.reindex(ticks + frame_tick_stride)
    before, after = start.active_weapon_id, end.active_weapon_id
    living = start.player_alive.eq(True) & end.player_alive.set_axis(ticks).eq(True)
    # Compare the two weapon values for the same video frame.
    after = after.set_axis(ticks)
    known = (
        before.notna()
        & after.notna()
        & start.player_alive.notna()
        & end.player_alive.set_axis(ticks).notna()
    )
    target = after.where(before.ne(after) & living, 0).where(known)
    packed_actions["weapon_select"] = target.fillna(65535).to_numpy(dtype=np.uint16)

    # Use NaN for unknown decimal values and the largest allowed number for unknown integers.
    # Empty inventory slots contain zero; an unknown inventory contains 65535 in every slot.
    for name in STATE_DTYPE.names:
        if name == "tick":
            continue

        values = start[name]
        if name == "inventory_ids":
            for i, items in enumerate(values):
                if not isinstance(items, (list, tuple, np.ndarray)):
                    packed_state[name][i] = 65535
                elif len(items) > 16:
                    raise ValueError("Inventory has more than 16 items")
                else:
                    packed_state[name][i, : len(items)] = items
            continue

        if name == "took_fire_damage":
            pair = state[name].reindex(np.column_stack((ticks - 1, ticks)).ravel()).astype("boolean")
            first = pair.iloc[::2].reset_index(drop=True)
            second = pair.iloc[1::2].reset_index(drop=True)
            values = first | second

        dtype = STATE_DTYPE.fields[name][0]
        if dtype.kind == "f":
            packed_state[name] = values.to_numpy(dtype=dtype, na_value=np.nan)
        else:
            maximum = np.iinfo(dtype).max
            numeric = pd.to_numeric(values, errors="coerce").astype("Float64")
            present = numeric.dropna()
            if ((present < 0) | (present > maximum) | (present % 1 != 0)).any():
                raise ValueError(f"State field {name} does not fit {dtype}")

            packed_state[name] = numeric.fillna(maximum).to_numpy(dtype=dtype)
    return packed_actions, packed_state
