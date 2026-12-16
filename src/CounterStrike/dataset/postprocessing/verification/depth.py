"""Check depth videos for broken frames and sudden changes."""

from pathlib import Path

import av
import numpy as np


def check_depth(path, clip_metadata, config):
    """Decode depth and report brief maximum-value flashes and sudden changes."""
    path = Path(path)
    result = dict(depth_present=path.is_file(), decoded_depth_frames=None, depth_decode_complete=False,
                  depth_error=None, depth_clear_spike_frames=[], depth_review_frames=[])
    if not path.is_file():
        return result, []

    settings = config.get("depth", {})
    sample_stride = int(settings.get("sample_stride", 8))
    maximum_value = int(settings.get("maximum_value", 65534))
    clear_fraction = float(settings.get("clear_fraction", .95))
    neighbor_fraction = float(settings.get("neighbor_fraction", .5))
    fraction_change = float(settings.get("fraction_change", .35))
    mean_change = float(settings.get("mean_change", .2))
    if sample_stride < 1 or not 0 <= maximum_value <= 65535:
        raise ValueError("Depth sampling stride or maximum-value threshold is invalid")

    if not 0 <= neighbor_fraction < clear_fraction <= 1:
        raise ValueError("Depth fractions must satisfy 0 <= neighbor < clear <= 1")

    if not 0 < fraction_change <= 1 or not 0 < mean_change <= 1:
        raise ValueError("Depth change thresholds must be in (0, 1]")

    rows, stamps, flags = [], [], []
    previous = None
    timestamp_tolerance = 1e-6
    fps = int(clip_metadata.get("fps", config["fps"]))
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            timestamp_tolerance = max(1e-6, min(float(stream.time_base or 0), .5 / fps))
            stream.thread_count = 2
            stream.codec_context.options = {"err_detect": "explode"}
            result.update(depth_width=stream.width, depth_height=stream.height)
            for index, frame in enumerate(container.decode(stream)):
                if frame.is_corrupt:
                    raise ValueError("Decoder reported a corrupt depth frame")

                values = frame.to_ndarray()
                if values.ndim != 2 or values.dtype.kind != "u" or values.dtype.itemsize != 2:
                    raise ValueError("Depth must contain one unsigned 16-bit channel")

                sample = values[::sample_stride, ::sample_stride]
                normalized = sample.astype(np.float32) / 65535
                rows.append(dict(frame=index, tick=int(clip_metadata["frame0_tick"]) + index * int(clip_metadata.get("frame_tick_stride", 2)),
                                 maximum_fraction=float(np.mean(sample >= maximum_value)),
                                 mean_change=0.0 if previous is None else float(np.abs(normalized - previous).mean())))
                stamps.append(float(frame.pts * frame.time_base) if frame.pts is not None else None)
                previous = normalized
            result.update(decoded_depth_frames=len(rows), depth_decode_complete=True)
    except (av.FFmpegError, ValueError, IndexError, OSError) as error:
        result["depth_error"] = str(error)
        flags.append("depth_decode_error")

    if result["depth_decode_complete"]:
        if len(rows) != int(clip_metadata["frames"]):
            flags.append("depth_frame_count")
        if not rows:
            flags.append("empty_depth")

    if rows and (result["depth_width"], result["depth_height"]) != (clip_metadata.get("width"), clip_metadata.get("height")):
        flags.append("depth_dimensions")

    if any(stamp is None for stamp in stamps) or any(abs(b - a - 1 / fps) > timestamp_tolerance + 1e-9 for a, b in zip(stamps, stamps[1:]) if a is not None and b is not None):
        flags.append("depth_timestamps")

    # A single near-empty frame between two normal frames matches the observed capture bug.
    # Other sudden changes may be real camera movement, so keep them for review only.
    for index, row in enumerate(rows):
        prior = rows[index - 1] if index else row
        following = rows[index + 1] if index + 1 < len(rows) else row
        spike = 0 < index < len(rows) - 1 and row["maximum_fraction"] > clear_fraction and max(prior["maximum_fraction"], following["maximum_fraction"]) < neighbor_fraction
        abrupt = abs(row["maximum_fraction"] - prior["maximum_fraction"]) > fraction_change or row["mean_change"] > mean_change
        if spike:
            result["depth_clear_spike_frames"].append(row["frame"])
        if spike or abrupt:
            result["depth_review_frames"].append(dict(row, clear_spike=spike))

    if result["depth_clear_spike_frames"]:
        flags.append("depth_clear_spike")
    return result, sorted(set(flags))
