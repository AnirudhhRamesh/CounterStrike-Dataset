"""Calculate training-label averages, standard deviations and ranges from WebDataset shards."""

import numpy as np
import pyarrow.parquet as pq

from dataset.cs2_dataset import CounterStrikeDataset

# Collect statistics for these numeric labels, leaving out IDs, buttons and categories.
NUMERIC_FIELDS = {
    "actions": {
        "delta_pitch",
        "delta_yaw"
    },
    "state": {
        "pitch",
        "yaw",
        "pos_x",
        "pos_y",
        "pos_z",
        "vel_x",
        "vel_y",
        "vel_z",
        "duck_amount",
        "health",
        "armor_value",
        "balance",
        "flash_duration",
        "ammo_clip",
        "ammo_reserve",
        "t_score",
        "ct_score",
        "kills",
    },
}


def compute_normalization_stats(root, split):
    """Calculate training-label statistics, counting each stored frame once."""
    # Use only the requested training matches, even if the shards contain other splits.
    match_ids = pq.read_table(split, columns=["match_id"])["match_id"].to_pylist()
    if not match_ids:
        raise ValueError("Training split is empty")

    if any(not isinstance(match_id, str) or not match_id for match_id in match_ids):
        raise ValueError("Training split requires nonempty match_id strings")

    dataset = CounterStrikeDataset(root)
    if "match_id" not in dataset.clips:
        raise ValueError("Shard metadata requires match_id for training selection")

    match_ids = set(match_ids)
    missing = match_ids - set(dataset.clips.match_id)
    if missing:
        raise ValueError(f"Training matches missing from WebDataset shards: {sorted(missing)}")

    clips = dataset.clips[dataset.clips.match_id.isin(match_ids)]
    frame_rates = clips.fps.unique()
    if len(frame_rates) != 1:
        raise ValueError("Compute normalization statistics separately for each frame rate")

    # Keep running totals rather than holding every training frame in memory.
    totals = {}
    frames = 0

    # Read the stored labels directly; video and audio do not need to be decoded.
    for row in clips.itertuples():
        actions = dataset.read_actions(row)
        states = dataset.read_states(row)
        frames += len(actions)
        for group, records in (("actions", actions), ("state", states)):
            for column in sorted(NUMERIC_FIELDS[group]):
                if column not in records.dtype.names:
                    raise ValueError(f"Missing label feature: {group}.{column}")

                values = records[column]
                # Missing integer values are stored as the largest value their type allows.
                if np.issubdtype(values.dtype, np.unsignedinteger):
                    values = values[values != np.iinfo(values.dtype).max]

                # Missing and infinite values must not contribute to the statistics.
                values = values.astype(np.float64)
                values = values[np.isfinite(values)]

                # Use sine and cosine for viewing angles so wraparound does not distort them.
                features = {column: values}
                if group == "state" and column in ("pitch", "yaw"):
                    radians = np.deg2rad(values)
                    features = {f"{column}_sin": np.sin(radians), f"{column}_cos": np.cos(radians)}

                for name, observations in features.items():
                    feature = f"{group}.{name}"
                    if feature not in totals:
                        totals[feature] = dict(count=0, mean=0.0, m2=0.0, min=float("inf"), max=float("-inf"))
                    _update(totals[feature], observations)

    # Report null statistics when a label has no known values.
    stats = {}
    for feature, total in totals.items():
        count = total["count"]
        stats[feature] = dict(
            count=count,
            mean=total["mean"] if count else None,
            std=float(np.sqrt(total["m2"] / count)) if count else None,
            min=total["min"] if count else None,
            max=total["max"] if count else None,
        )
    return dict(fps=int(frame_rates[0]), clips=len(clips), frames=frames, stats=stats)


def merge_normalization_stats(reports):
    """Combine saved match statistics without loading their shards again."""
    reports = list(reports)
    if not reports:
        raise ValueError("No training match statistics to combine")

    rates = {report["fps"] for report in reports}
    if len(rates) != 1:
        raise ValueError("Normalization requires one frame rate")

    stats = {}
    for feature in sorted({name for report in reports for name in report["stats"]}):
        values = [report["stats"][feature] for report in reports if feature in report["stats"] and report["stats"][feature]["count"]]
        count = sum(value["count"] for value in values)
        if count:
            mean = sum(value["count"] * value["mean"] for value in values) / count
            variance = sum(value["count"] * (value["std"]**2 + (value["mean"] - mean)**2) for value in values) / count
            stats[feature] = dict(count=count, mean=mean, std=float(np.sqrt(variance)),
                                  min=min(value["min"] for value in values), max=max(value["max"] for value in values))
        else:
            stats[feature] = dict(count=0, mean=None, std=None, min=None, max=None)
    return dict(fps=rates.pop(), clips=sum(report["clips"] for report in reports), frames=sum(report["frames"] for report in reports), stats=stats)


def _update(total, values):
    """Update a label's count, average, spread and range using one clip."""
    if not values.size:
        return

    count = total["count"]
    batch_count = values.size
    batch_mean = float(values.mean())

    combined_count = count + batch_count
    difference = batch_mean - total["mean"]

    # Include the spread within this clip and the difference between the two averages.
    # m2 keeps the total squared distance from the average, used for standard deviation.
    total["m2"] += float(np.square(values - batch_mean).sum())
    total["m2"] += difference**2 * count * batch_count / combined_count

    total["mean"] += difference * batch_count / combined_count
    total["count"] = combined_count
    total["min"] = min(total["min"], float(values.min()))
    total["max"] = max(total["max"], float(values.max()))
