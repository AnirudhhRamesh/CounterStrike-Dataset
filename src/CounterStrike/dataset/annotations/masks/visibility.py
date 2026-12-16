"""Project approximate player bounds and check sightlines against map geometry."""

from itertools import product

import numpy as np
import pandas as pd
from awpy import Demo
from demoparser2 import DemoParser

from dataset.preprocessing.extract import get_active_player_ids


NEAR_DEPTH = 1.0
BOX_CORNERS = np.array(list(product([-1, 1], [-1, 1], [0, 1])), dtype=float)
BOX_FACES = ([0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3])


def read_eye_offsets(demo_path):
    """Read each player's recorded camera offset with Awpy."""
    properties = [f"m_vecViewOffset.m_vec{axis}" for axis in "XYZ"]
    offsets = Demo(str(demo_path)).ticks(props=properties, players_only=True).to_pandas()
    # AWpy can include unassigned connections; use preprocessing's participant rule.
    parser = DemoParser(str(demo_path))
    freezes = parser.parse_event("round_freeze_end")
    players = parser.parse_ticks(["team_num"], ticks=freezes.tick.tolist())
    identities = get_active_player_ids(players, freezes.tick)
    if len(identities) != 10:
        raise ValueError(f"Camera annotation expected ten active players at freeze end, found {len(identities)}")

    offsets["player_id"] = offsets.steamid.astype(str).map(identities)
    missing = set(identities.values()) - set(offsets.player_id.dropna())
    if missing:
        raise ValueError(f"Awpy camera offsets are missing player IDs: {sorted(missing)}")
    offsets = offsets[offsets.player_id.notna()].drop_duplicates(["tick", "player_id"], keep="last")
    names = {property: f"eye_offset_{axis}" for property, axis in zip(properties, "xyz")}
    return offsets.rename(columns=names)[["tick", "player_id", *names.values()]].astype({"player_id": "uint16"})


def smoke_intervals(events, clips):
    """Pair smoke deployment and expiry, stopping at round end when expiry is absent."""
    rows = []
    for event in events[events.event.eq("smokegrenade_detonate")].itertuples():
        position = np.array([event.event_x, event.event_y, event.event_z], dtype=float)
        if not np.isfinite(position).all():
            raise ValueError(f"Smoke at tick {event.tick} has no recorded position")

        current = clips[clips.round_idx.eq(event.round_idx)]
        if current.empty:
            continue

        end = int(current.round_end_tick.max())
        expired = events[events.event.eq("smokegrenade_expired") & events.round_idx.eq(event.round_idx)
                         & events.entity_id.eq(event.entity_id) & events.tick.gt(event.tick)]
        if pd.notna(event.entity_id) and not expired.empty:
            end = min(end, int(expired.tick.min()))
        rows.append(dict(start_tick=int(event.tick), end_tick=end, position=position))
    return rows


def _clip_face(polygon, normal, offset):
    """Keep the part of a polygon on the inside of one camera plane."""
    clipped = []
    for start, end in zip(polygon, polygon[1:] + polygon[:1]):
        start_distance = start @ normal - offset
        end_distance = end @ normal - offset
        if start_distance >= 0:
            clipped.append(start)
        if (start_distance >= 0) != (end_distance >= 0):
            fraction = start_distance / (start_distance - end_distance)
            clipped.append(start + fraction * (end - start))
    return clipped


def _clip_box_to_view(view, focal, width, height):
    """Clip the body box faces against the near plane and four screen edges."""
    half_width, half_height = width / (2 * focal), height / (2 * focal)
    normals = np.array([[0, 0, 1], [-1, 0, half_width], [1, 0, half_width],
                        [0, -1, half_height], [0, 1, half_height]])
    offsets = [NEAR_DEPTH, 0, 0, 0, 0]
    distances = view @ normals.T - offsets
    if (distances < 0).all(axis=0).any():
        return np.empty((0, 3))

    visible = []
    for face in BOX_FACES:
        polygon = list(view[face])
        for normal, offset in zip(normals, offsets):
            polygon = _clip_face(polygon, normal, offset)
            if not polygon:
                break
        visible.extend(polygon)
    return np.asarray(visible)


def project_players(observer, players, checker, fov, width, height, smokes, config):
    """Return projected body bounds with map visibility and possible smoke obstruction."""
    pitch, yaw = np.deg2rad([observer.pitch, observer.yaw])
    forward = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    basis = np.stack([right, np.cross(right, forward), forward])
    eye = np.array([observer.pos_x + observer.eye_offset_x, observer.pos_y + observer.eye_offset_y,
                    observer.pos_z + observer.eye_offset_z])
    zoom = fov["weapons"].get(str(int(observer.active_weapon_id)), {}).get(str(int(observer.zoom_level)))
    if observer.zoom_level and zoom is None:
        raise ValueError(f"Missing FOV for weapon {observer.active_weapon_id}, zoom {observer.zoom_level}")

    horizontal = zoom["horizontal_degrees"] if zoom else 106.26019596567032
    focal = width / (2 * np.tan(np.deg2rad(horizontal) / 2))
    records = []
    for target in players:
        if target.player_id == observer.player_id or not target.player_alive:
            continue

        origin = np.array([target.pos_x, target.pos_y, target.pos_z])
        body_height = config["standing_height"] + target.duck_amount * (config["crouching_height"] - config["standing_height"])
        bounds = origin + BOX_CORNERS * [config["player_half_width"], config["player_half_width"], body_height]
        view = (bounds - eye) @ basis.T
        if view[:, 2].max() <= NEAR_DEPTH:
            continue

        if view[:, 2].min() <= NEAR_DEPTH:
            view = _clip_box_to_view(view, focal, width, height)
            if not len(view):
                continue

        pixels = view[:, :2] / view[:, 2, None] * [focal, -focal] + [width / 2, height / 2]
        lower = np.maximum(np.floor(pixels.min(axis=0)), [0, 0]).astype(int)
        upper = np.minimum(np.ceil(pixels.max(axis=0)), [width, height]).astype(int)
        if np.any(upper <= lower):
            continue
        box = [*lower.tolist(), *upper.tolist()]

        # Sample the head, chest, pelvis and both shoulders rather than one center point.
        points = origin + np.array([[0, 0, body_height * z] for z in (0.9, 0.65, 0.4)]
                                  + [[0, -12, body_height * 0.65], [0, 12, body_height * 0.65]])
        in_front = (points - eye) @ forward > NEAR_DEPTH
        line_of_sight = any(checker.is_visible(tuple(eye), tuple(point)) for point in points[in_front])
        smoke_possible = False
        segments = points - eye
        for smoke in smokes:
            center = np.asarray(smoke["position"], dtype=float) + [0, 0, config["smoke_center_height"]]
            fraction = np.clip(((center - eye) * segments).sum(axis=1) / np.maximum((segments * segments).sum(axis=1), 1e-9), 0, 1)
            if np.any(np.linalg.norm(eye + fraction[:, None] * segments - center, axis=1) < config["smoke_radius"]):
                smoke_possible = True
                break

        records.append(dict(player_id=int(target.player_id), relation="teammate" if target.team_num == observer.team_num else "enemy",
                            bbox=box, line_of_sight=line_of_sight, smoke_possible=smoke_possible,
                            visible=line_of_sight and not smoke_possible))
    return records
