"""Describe mask label IDs and recover separate masks from a label image."""

import numpy as np

MASK_ENCODING = "uint8 label IDs; FFV1 lossless"


def mask_label_map(player_slots, player_colors, dropped_color):
    """Assign fixed IDs to the viewmodel, player bodies and world weapons."""
    labels = {"0": dict(kind="background"), "1": dict(kind="fp_viewmodel"),
              "22": dict(kind="weapon", player_slot=0, rgb=dropped_color.tolist())}
    for slot, pov in player_slots.items():
        labels[str(2 + pov)] = dict(kind="player", player_slot=int(slot), pov_idx=int(pov))
        labels[str(12 + pov)] = dict(kind="weapon", player_slot=int(slot), pov_idx=int(pov), rgb=(player_colors[pov] // 2).tolist())
    return labels


def mask_palette(metadata, pov_idx):
    """Get the display color of each label in a POV's mask."""
    by_pov = {entry["pov_idx"]: entry for entry in metadata["player_colors"].values()}
    palette = np.zeros((256, 3), dtype=np.uint8)
    for label, entry in metadata["label_map"].items():
        if entry["kind"] == "fp_viewmodel":
            palette[int(label)] = by_pov[pov_idx]["weapon_rgb"]
        elif entry["kind"] == "player":
            palette[int(label)] = by_pov[entry["pov_idx"]]["player_rgb"]
        elif entry["kind"] == "weapon":
            palette[int(label)] = entry["rgb"]
    return palette


def split_mask_labels(image, metadata):
    """Recover the three mutually exclusive masks from one uint8 label image."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Mask labels must be a two-dimensional uint8 image")
    labels = metadata["label_map"]
    unknown = set(map(int, np.unique(image))) - set(map(int, labels))
    if unknown:
        raise ValueError(f"Unknown mask label IDs: {sorted(unknown)}")

    viewmodel = np.zeros_like(image)
    players = np.zeros_like(image)
    weapons = np.zeros((*image.shape, 3), dtype=np.uint8)
    for value, info in labels.items():
        pixels = image == int(value)
        if info["kind"] == "fp_viewmodel":
            viewmodel[pixels] = 1
        elif info["kind"] == "player":
            players[pixels] = info["player_slot"]
        elif info["kind"] == "weapon":
            weapons[pixels] = info["rgb"]
    return dict(fp_viewmodel=viewmodel, weapons=weapons, other_players=players)
