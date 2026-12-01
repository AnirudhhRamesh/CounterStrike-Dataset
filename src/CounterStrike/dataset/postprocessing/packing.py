"""Pack rendered clips and their action/state labels into WebDataset shards."""

import io
import json
import random
import tarfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

from dataset.labels.alignment import pack_clip_labels
from dataset.labels.masks import MASK_ENCODING
from dataset.utils import get_clip_path, get_match_path

# Store each clip's identity, timing and measured media counts in its packed metadata.
MASK_FILES = ("masks.mkv",)

SAMPLE_FIELDS = (
    "sample_key", "map", "match_id", "round_idx", "pov_idx", "player_id", "team_side",
    "frame0_tick", "frames", "fps", "frame_tick_stride", "num_audio_samples", "audio_sample_rate", "audio_channels",
)


def _add_bytes(shard, name, body):
    """Add an in-memory file to the tar shard."""
    info = tarfile.TarInfo(name)
    info.size = len(body)
    shard.addfile(info, io.BytesIO(body))


def _compact_modality_metadata(samples):
    """Store shared settings once and retain only fields that differ between samples."""
    records = list(samples.values())
    shared = {key: value for key, value in records[0].items()
              if all(key in record and record[key] == value for record in records[1:])}
    overrides = {key: {field: value for field, value in record.items() if field not in shared}
                 for key, record in samples.items()}
    return dict(shared=shared, samples={key: value for key, value in overrides.items() if value})


def _pack_clip(shard, clip, match_directory, actions, states, companions=None):
    """Write clip files and return the settings needed to interpret optional modalities."""
    # Align labels to the captured frames and store them directly in the tar.
    packed_actions, packed_states = pack_clip_labels(actions, states, player_id=int(clip.player_id),
                                                    frame0_tick=int(clip.frame0_tick), frames=int(clip.frames), frame_tick_stride=int(clip.frame_tick_stride))
    for name, array in (("actions", packed_actions), ("states", packed_states)):
        body = io.BytesIO()
        np.save(body, array, allow_pickle=False)
        _add_bytes(shard, f"{clip.sample_key}.{name}.npy", body.getvalue())

    # Copy the recorded media without changing its encoding.
    clip_path = match_directory / get_clip_path(clip.round_idx, clip.pov_idx)
    for name in ("rgb.mp4", "audio.flac"):
        shard.add(clip_path / name, arcname=f"{clip.sample_key}.{name}", recursive=False)

    metadata = {field: getattr(clip, field) for field in SAMPLE_FIELDS}
    metadata = {key: value.item() if isinstance(value, np.generic) else value for key, value in metadata.items()}
    _add_bytes(shard, f"{clip.sample_key}.metadata.json", json.dumps(metadata).encode())
    annotations = {}
    for name, companion in (companions or {}).items():
        if name == "depth":
            directory = clip_path
            filenames = ("depth.mkv",)
            details = json.loads((directory / "metadata.json").read_text())["depth"].copy()
        else:
            directory = clip_path / "annotations"
            filenames = MASK_FILES
            details = json.loads((directory / "metadata.json").read_text())
            if details.get("encoding") != MASK_ENCODING or not details.get("label_map"):
                raise ValueError("Masks must use the lossless label-ID encoding; regenerate older RGB masks")
        for filename in filenames:
            companion.add(directory / filename, arcname=f"{clip.sample_key}.{filename}", recursive=False)
        for field in ("frames", "fps", "frame0_tick"):
            if field in details and details[field] != metadata[field]:
                raise ValueError(f"{name} {field} differs from base: {clip.sample_key}")
        annotations[name] = {field: value for field, value in details.items()
                             if field not in (*SAMPLE_FIELDS, "bytes")}
    return annotations


def pack_webdataset(dataset, output, *, clips_path, rounds_per_shard=5, seed=42, match_id=None, modalities=(), on_status=None):
    """Pack each verified match into shards without assigning a dataset split."""
    dataset, output = Path(dataset), Path(output)
    if set(modalities) - {"depth", "masks"} or len(set(modalities)) != len(modalities):
        raise ValueError("Optional shard modalities are depth and masks")
    if rounds_per_shard < 1:
        raise ValueError("rounds_per_shard must be positive")

    # Pack the supplied verified clips using their decoded frame counts.
    clips_table = pd.read_parquet(clips_path)
    if match_id is not None:
        clips_table = clips_table[clips_table.match_id.eq(match_id)]

    clips_table = clips_table.rename(columns={"num_frames": "frames"})
    clips_table = clips_table.sort_values(["map", "match_id", "round_idx", "pov_idx"])
    shards = []

    # Each match can be packed as soon as its recordings pass verification.
    for (map_name, match_id), match_clips in clips_table.groupby(["map", "match_id"], sort=True):
        rounds = list(match_clips.groupby("round_idx", sort=True))
        random.Random(seed).shuffle(rounds)
        directory = output / "shards" / get_match_path(map_name, match_id)
        match_directory = dataset / "clips" / get_match_path(map_name, match_id)
        directory.mkdir(parents=True, exist_ok=True)

        shard_starts = range(0, len(rounds), rounds_per_shard)
        packed_clips = 0
        for shard_idx, start in enumerate(shard_starts):
            shard_label = f"Shard {shard_idx + 1}/{len(shard_starts)}"
            if on_status is not None:
                on_status(f"{packed_clips}/{len(match_clips)} clips packed · {shard_label}")

            shard_rounds = rounds[start:start + rounds_per_shard]
            shard_path = directory / f"{shard_idx:06d}.tar"
            paths = {"base": shard_path, **{name: directory / f"{shard_idx:06d}.{name}.tar" for name in modalities}}
            for path in paths.values():
                if path.exists():
                    raise FileExistsError(path)
            temporary_paths = {name: path.with_suffix(".tar.tmp") for name, path in paths.items()}
            published = []
            sample_count = frame_count = 0
            try:
                with ExitStack() as stack:
                    archives = {name: stack.enter_context(tarfile.open(path, "w")) for name, path in temporary_paths.items()}
                    companions = {name: archives[name] for name in modalities}
                    companion_metadata = {name: {} for name in modalities}
                    for _, round_clips in shard_rounds:
                        first_tick = int(round_clips.frame0_tick.min())
                        last_tick = int((round_clips.frame0_tick + round_clips.frames * round_clips.frame_tick_stride).max())
                        filters = [("tick", ">=", first_tick - 1), ("tick", "<=", last_tick)]
                        actions = pd.read_parquet(match_directory / "actions.parquet", filters=filters)
                        states = pd.read_parquet(match_directory / "states.parquet", filters=filters)

                        for clip in round_clips.itertuples():
                            annotations = _pack_clip(archives["base"], clip, match_directory, actions, states, companions)
                            for name, details in annotations.items():
                                companion_metadata[name][clip.sample_key] = details
                            sample_count += 1
                            frame_count += int(clip.frames)
                            if on_status is not None:
                                on_status(f"{packed_clips + sample_count}/{len(match_clips)} clips packed · {shard_label}")

                    for name, records in companion_metadata.items():
                        _add_bytes(archives[name], "metadata.json", json.dumps(_compact_modality_metadata(records)).encode())

                # Publish the base last, after all companions have been closed successfully.
                if on_status is not None:
                    on_status(f"Finishing {shard_label.lower()}")
                for name in (*modalities, "base"):
                    temporary_paths[name].rename(paths[name])
                    published.append(paths[name])
            except BaseException:
                for path in published:
                    path.unlink(missing_ok=True)
                raise
            finally:
                for path in temporary_paths.values():
                    path.unlink(missing_ok=True)

            entry = dict(file=shard_path.relative_to(output).as_posix(), map=map_name, match_id=match_id,
                         samples=sample_count, rounds=len(shard_rounds), frames=frame_count, bytes=shard_path.stat().st_size)
            for name in ("depth", "masks"):
                entry[f"{name}_file"] = paths[name].relative_to(output).as_posix() if name in paths else None
                entry[f"{name}_bytes"] = paths[name].stat().st_size if name in paths else None
            shards.append(entry)
            packed_clips += sample_count

    # Keep previously packed matches when adding a newly verified match.
    if on_status is not None:
        on_status("Writing shard index")
    index_path = output / "indexes/shards.parquet"
    types = dict(file="string", map="string", match_id="string", samples="int64", rounds="int64", frames="int64", bytes="int64",
                 depth_file="string", masks_file="string", depth_bytes="Int64", masks_bytes="Int64")
    index = pd.DataFrame(shards, columns=list(types)).astype(types)
    if index_path.exists():
        previous = pd.read_parquet(index_path)
        index = pd.concat([previous, index], ignore_index=True)
    index = index.sort_values(["map", "match_id", "file"]).reset_index(drop=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = index_path.with_suffix(".tmp.parquet")
    try:
        index.to_parquet(temporary, index=False, compression="zstd")
        temporary.replace(index_path)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(samples=len(clips_table), shards=shards, seed=seed, rounds_per_shard=rounds_per_shard)
