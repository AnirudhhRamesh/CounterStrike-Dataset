"""Small helpers used by the renderer."""

import hashlib
import json
from pathlib import Path


class CS2StartupError(RuntimeError):
    """CS2 failed before demo playback began."""


def ticks_per_frame(fps):
    """Get the number of 64-Hz demo ticks covered by each video frame."""
    if type(fps) is not int or fps < 1 or fps > 64 or 64 % fps:
        raise ValueError("video.fps must be a positive integer that divides 64 (for example 16, 32 or 64)")
    return 64 // fps

def ticks_to_seconds(ticks, tick_rate=64):
    """Convert demo ticks to seconds, using 64 ticks per second by default."""
    return ticks / tick_rate


def get_capture_end_tick(clip, fps=32):
    """Fit whole video frames inside the processed clip's tick interval."""
    stride = ticks_per_frame(fps)
    start = int(clip["start_tick"])
    end = int(clip["end_tick"])
    return start + (end - start) // stride * stride


def get_match_path(map_name, match_id):
    """Get the map and match directory relative to the dataset root."""
    return Path(f"map={map_name}/match={match_id}")

def get_clip_path(round_idx, pov_idx):
    """Get the round and POV directory relative to the match directory."""
    return Path(f"round={round_idx:03d}/pov={pov_idx:02d}")


def sha256(path):
    """Return the SHA256 hash of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def write_json(path, data):
    """Write a complete JSON file, replacing the old file after writing succeeds."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")

    temporary.replace(path)
