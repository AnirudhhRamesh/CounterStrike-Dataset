"""Decode rendered clips, measure media quality and flag problems."""

import hashlib
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from dataset.labels.actions_states import BUTTONS
from dataset.labels.alignment import pack_clip_labels
from dataset.postprocessing.verification.depth import check_depth
from dataset.utils import read_match_table


def intervals(mask, minimum):
    """Find consecutive true values and return their start and stop positions."""
    mask = np.asarray(mask, dtype=bool)
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return [
        [int(a), int(b)]
        for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
        if b - a >= minimum
    ]


def decode_video(path, clip_metadata, config, decoder="cpu"):
    """Decode every frame and measure timing, black frames and frozen views."""
    from av.codec.hwaccel import HWAccel

    metrics = dict(
        decoded_video_frames=None,
        partial_video_frames=0,
        video_decode_complete=False,
        video_start_time=None,
        video_end_time=None,
        video_timestamp_errors=0,
        width=None,
        height=None,
        black_intervals=[],
        frozen_intervals=[],
        video_error=None,
    )
    thumbs, pts, black, frozen, detailed = {}, [], [], [], []
    previous = None
    flags = []
    fps = config["fps"]
    hardware = HWAccel("cuda", allow_software_fallback=False) if decoder == "cuda" else None
    try:
        with av.open(str(path), hwaccel=hardware) as container:
            stream = container.streams.video[0]
            stream.thread_count = 2
            stream.codec_context.options = {"err_detect": "explode"}
            metrics.update(width=stream.width, height=stream.height)
            for index, frame in enumerate(container.decode(stream)):
                if frame.is_corrupt:
                    raise ValueError("Decoder reported a corrupt video frame")

                stamp = float(frame.pts * frame.time_base) if frame.pts is not None else None
                pts.append(stamp)
                gray = frame.reformat(
                    width=config["thumbnail_width"],
                    height=config["thumbnail_height"],
                    format="gray",
                ).to_ndarray()
                black.append(
                    float(np.mean(gray <= config["black_pixel_threshold"]))
                    >= config["black_pixel_fraction"]
                )
                difference = (
                    float(np.abs(gray.astype(np.int16) - previous).mean())
                    if previous is not None
                    else float("inf")
                )
                frozen.append(difference <= config["freeze_difference"])
                h, w = gray.shape
                scene = gray[h // 5 : h * 3 // 5, w // 4 : w * 3 // 4]
                detailed.append(float(scene.std()) >= config["freeze_min_scene_std"])

                # Keep the comparison image until the view changes enough.
                # Small movements can add up, so comparing only neighboring frames could report a freeze.
                if difference > config["freeze_difference"]:
                    previous = gray.astype(np.int16)

                # Keep small images so short alive views still provide enough comparison frames.
                tick = clip_metadata["frame0_tick"] + index * 2
                thumbs[tick] = gray

                metrics["partial_video_frames"] = index + 1
            metrics["decoded_video_frames"] = len(pts)
            metrics["video_decode_complete"] = True
    except (av.FFmpegError, ValueError, IndexError, OSError) as error:
        metrics["video_error"] = str(error)
        flags.append("video_decode_error")
    if pts:
        metrics["video_timestamps_sha256"] = hashlib.sha256(np.asarray(pts, dtype=np.float64).tobytes()).hexdigest()
        metrics["video_start_time"] = pts[0]
        metrics["video_end_time"] = pts[-1] + 1 / fps if pts[-1] is not None else None
        errors = sum(p is None for p in pts)
        errors += sum(abs(b - a - 1 / fps) > 1e-6 for a, b in zip(pts, pts[1:]) if a is not None and b is not None)
        metrics["video_timestamp_errors"] = errors
        if errors:
            flags.append("video_timestamps")
    elif metrics["video_decode_complete"]:
        flags.append("empty_video")

    metrics["black_intervals"] = intervals(black, 1)
    metrics["black_frame_fraction"] = float(np.mean(black)) if black else None
    metrics["frozen_intervals"] = intervals(frozen, int(np.ceil(config["freeze_seconds"] * fps)))
    minimum = int(np.ceil(config["freeze_seconds"] * fps))

    # A static view of smoke, flash or a blank wall is not enough to confirm a frozen video.
    metrics["detailed_frozen_intervals"] = intervals(
        np.asarray(frozen, dtype=bool) & np.asarray(detailed, dtype=bool), minimum
    )
    metrics["low_detail_static_intervals"] = intervals(
        np.asarray(frozen, dtype=bool) & ~np.asarray(detailed, dtype=bool), minimum
    )
    # Dark sections are normal gameplay; reject only a completely decoded, entirely black clip.
    if metrics["video_decode_complete"] and black and all(black):
        flags.append("black_video")

    if metrics["decoded_video_frames"] is not None and metrics[
        "decoded_video_frames"
    ] != clip_metadata.get("frames"):
        flags.append("video_frame_count")

    if metrics["width"] is not None and (metrics["width"], metrics["height"]) != (
        clip_metadata.get("width"),
        clip_metadata.get("height"),
    ):
        flags.append("video_dimensions")

    return metrics, flags, thumbs


def decode_audio(path, clip_metadata, config):
    """Decode all audio and measure timing, silence and clipping."""
    result = dict(
        decoded_audio_samples_per_channel=None,
        partial_audio_samples_per_channel=0,
        audio_decode_complete=False,
        audio_sample_rate=None,
        audio_channels=None,
        audio_bits_per_sample=None,
        audio_start_time=None,
        audio_end_time=None,
        audio_timestamp_errors=0,
        audio_peak=None,
        audio_clipped_fraction=None,
        audio_silent_intervals=[],
        audio_error=None,
    )
    flags, silent = [], []
    count, peak, clipped, values = 0, 0.0, 0, 0
    try:
        with av.open(str(path)) as container:
            stream = container.streams.audio[0]
            stream.codec_context.options = {"err_detect": "explode"}

            # Read the original audio bit depth from the FLAC header before decoding.
            with open(path, "rb") as source:
                header = source.read(26)
            bits = (
                ((int.from_bytes(header[18:26], "big") >> 36) & 31) + 1
                if header[:4] == b"fLaC"
                else None
            )
            result["audio_bits_per_sample"] = bits
            for frame in container.decode(stream):
                rate, channels = frame.sample_rate, len(frame.layout.channels)
                stamp = float(frame.pts * frame.time_base) if frame.pts is not None else None
                if count == 0:
                    result.update(audio_sample_rate=rate, audio_channels=channels, audio_start_time=stamp)

                if rate != result["audio_sample_rate"] or channels != result["audio_channels"]:
                    raise ValueError("Audio format changed within clip")

                start = result["audio_start_time"]
                if (
                    stamp is None
                    or start is None
                    or abs(stamp - start - count / rate) > 1.01 / rate
                ):
                    result["audio_timestamp_errors"] += 1

                data = frame.to_ndarray()
                if np.issubdtype(data.dtype, np.integer):
                    scale = float(2 ** (np.iinfo(data.dtype).bits - 1))
                    data = data.astype(np.float32) / scale

                if frame.format.is_planar:
                    samples = data.T
                else:
                    samples = data.reshape(-1, channels)

                absolute = np.abs(samples)
                peak = max(peak, float(absolute.max(initial=0)))
                clipped += int(np.count_nonzero(absolute >= config["audio_clipping_amplitude"]))
                values += absolute.size
                mask = np.max(absolute, axis=1) <= config["audio_silence_amplitude"]
                for a, b in intervals(mask, 1):
                    a, b = count + a, count + b
                    if silent and silent[-1][1] == a:
                        silent[-1][1] = b
                    else:
                        silent.append([a, b])
                count += frame.samples
                result["partial_audio_samples_per_channel"] = count
                result["audio_end_time"] = (
                    stamp + frame.samples / rate if stamp is not None else None
                )
            result.update(
                decoded_audio_samples_per_channel=count,
                audio_decode_complete=True,
                audio_peak=peak,
                audio_clipped_fraction=clipped / values if values else 0,
            )
    except (av.FFmpegError, ValueError, IndexError, OSError) as error:
        result["audio_error"] = str(error)
        flags.append("audio_decode_error")
    rate = result["audio_sample_rate"]
    if rate:
        result["audio_silent_intervals"] = [
            x for x in silent if x[1] - x[0] >= rate * config["audio_silence_seconds"]
        ]
        if result["audio_silent_intervals"]:
            flags.append("audio_silence")

    if result["audio_decode_complete"] and not count:
        flags.append("empty_audio")

    for key, actual, expected in [
        ("audio_channels", result["audio_channels"], clip_metadata.get("audio_channels", 2)),
        ("audio_sample_rate", rate, clip_metadata.get("audio_sample_rate")),
        (
            "audio_sample_count",
            result["decoded_audio_samples_per_channel"],
            clip_metadata.get("audio_samples"),
        ),
    ]:
        if actual is not None and expected is not None and actual != expected:
            flags.append(key)
    if result["audio_timestamp_errors"]:
        flags.append("audio_timestamps")

    if (
        result["audio_clipped_fraction"]
        and result["audio_clipped_fraction"] >= config["audio_clipping_fraction"]
    ):
        flags.append("audio_clipping")

    return result, flags


def movement_without_input(path, actions, player_states, fps):
    """Find sustained camera travel while the living, grounded player has no movement keys held."""
    cameras = pq.read_table(path, columns=["frame_idx", "view_matrix"], filters=[("camera_kind", "=", "pov")], partitioning=None)
    cameras = cameras.sort_by("frame_idx")
    if not np.array_equal(cameras["frame_idx"].to_numpy(), np.arange(len(actions))):
        raise ValueError("Expected one POV camera per captured frame")

    view = np.stack(cameras["view_matrix"].to_numpy()).astype(np.float64).reshape(len(actions), 4, 4)
    if not np.isfinite(view).all():
        raise ValueError("Nonfinite POV camera matrix")

    # Undo the view rotation and translation to measure travel in world coordinates.
    origin = -(view[:, :3, :3].transpose(0, 2, 1) @ view[:, :3, 3:4])
    speed = np.linalg.norm(np.diff(origin[:, :2, 0], axis=0), axis=1) * fps

    # Each packed action covers the two ticks leading to the next frame.
    # Require ground contact at both endpoints and at the tick between them.
    ticks = actions["tick"]
    states = player_states[["tick", "player_alive", "grounded"]].set_index("tick").reindex(np.arange(ticks[0], int(ticks[-1]) + 1))
    grounded = (states.player_alive & states.grounded).fillna(False).to_numpy(dtype=bool)
    at_frame = grounded[::2]
    on_ground = at_frame[:-1] & grounded[1::2] & at_frame[1:]
    direction_bits = sum(1 << bit for bit, name in enumerate(BUTTONS) if name in ("forward", "back", "left", "right"))
    no_direction = (actions["buttons"][:-1] & direction_bits) == 0
    # Report two seconds of sustained running-speed travel for review.
    return intervals(on_ground & no_direction & (speed > 100) & (speed < 500), 2 * fps)


def check_clip(folder, clip_metadata, config, decoder="cpu", *, labels=None):
    """Compare one clip’s decoded media and labels with its capture metadata."""
    folder = Path(folder)
    result = dict(
        match_id=clip_metadata["match_id"],
        round_id=int(clip_metadata.get("round_id", clip_metadata.get("round_idx"))),
        pov_id=int(clip_metadata["pov_idx"]),
        sample_key=clip_metadata["sample_key"],
        expected_frames=clip_metadata.get("frames"),
        frame0_tick=clip_metadata["frame0_tick"],
        decoder=decoder,
        flags=[],
        missing_files=[],
        actions_rows=None,
        state_rows=None,
        frozen_moving_intervals=[],
        movement_without_input_intervals=None,
        audio_video_duration_delta=None,
        audio_video_start_delta=None,
        duplicate_pov_ids=[],
        duplicate_comparisons=[],
    )
    required_files = ["rgb.mp4", "audio.flac"]
    render_config = clip_metadata.get("render_config")
    if isinstance(render_config, dict) and render_config.get("capture_poses"):
        required_files.append("cameras.parquet")

    for name in required_files:
        if not (folder / name).is_file():
            result["missing_files"].append(name)
    if result["missing_files"]:
        result["flags"].append("missing_file")

    # Decode both media files completely before checking them against the labels.
    video, flags, thumbs = decode_video(folder / "rgb.mp4", clip_metadata, config, decoder)
    result.update(video)
    result["flags"].extend(flags)
    audio, flags = decode_audio(folder / "audio.flac", clip_metadata, config)
    result.update(audio)
    result["flags"].extend(flags)

    depth, flags = check_depth(folder / "depth.mkv", clip_metadata, config)
    result.update(depth)
    result["flags"].extend(flags)

    # Check frame counts and source ticks, then compare frozen footage with player movement.
    try:
        if labels is None:
            match_path = folder.parent.parent
            labels = (read_match_table(match_path, "actions"), read_match_table(match_path, "state"))

        if isinstance(labels, str):
            raise ValueError(labels)

        actions, states = labels
        stride = clip_metadata.get("frame_tick_stride", 2)
        if clip_metadata.get("fps", 32) != config["fps"] or stride != 2:
            raise ValueError("QA currently requires 32 FPS and two demo ticks per frame")

        frames = int(clip_metadata["frames"])
        if frames < 1:
            raise ValueError("Clip must contain at least one frame")

        player_id = clip_metadata.get("player_id", clip_metadata["pov_idx"])
        start = int(clip_metadata["frame0_tick"])
        player_actions = actions[actions.player_id.eq(player_id)]
        player_states = states[states.player_id.eq(player_id)]
        for name, selected in (("actions", player_actions), ("states", player_states)):
            if selected.tick.duplicated().any():
                raise ValueError(f"Duplicate {name} ticks")

            required = np.arange(start, start + frames * 2 + 1)
            if not np.isin(required, selected.tick).all():
                raise ValueError(f"Missing {name} ticks")
        a, s = pack_clip_labels(player_actions, player_states, player_id=player_id, frame0_tick=start, frames=frames)
        result["actions_rows"], result["state_rows"] = len(a), len(s)
        n = result["decoded_video_frames"]
        if len(a) != len(s) or (n is not None and len(s) != n):
            result["flags"].append("label_frame_count")

        ticks = clip_metadata["frame0_tick"] + np.arange(len(s), dtype=np.int64) * 2
        if not np.array_equal(a["tick"], s["tick"]) or not np.array_equal(s["tick"], ticks):
            result["flags"].append("label_ticks")

        camera_path = folder / "cameras.parquet"
        if camera_path.is_file():
            try:
                result["movement_without_input_intervals"] = movement_without_input(camera_path, a, player_states, config["fps"])
            except (ValueError, OSError, TypeError) as error:
                result["flags"].append("camera_integrity")
                result["camera_error"] = str(error)

        # Different players can watch the same person after death. Compare only while each is alive.
        thumbs = {
            tick: image
            for tick, image in thumbs.items()
            if (tick - clip_metadata["frame0_tick"]) // 2 < len(s)
            and s["player_alive"][(tick - clip_metadata["frame0_tick"]) // 2]
        }
        for begin, end in result["detailed_frozen_intervals"]:
            # Skip edge frames, where normal camera movement can follow its demo angle by one frame.
            segment = s[begin + 1 : min(end - 1, len(s))]
            if len(segment) < 2 or not np.all(segment["player_alive"]):
                continue

            moved = (
                max(float(np.ptp(segment[k])) for k in ["pos_x", "pos_y", "pos_z"])
                > config["motion_units"]
            )
            turned = (
                max(float(np.ptp(np.unwrap(np.deg2rad(segment[k])))) * 180 / np.pi for k in ["pitch", "yaw"])
                > config["motion_degrees"]
            )
            if moved or turned:
                result["frozen_moving_intervals"].append([begin, end])
        if result["frozen_moving_intervals"]:
            result["flags"].append("frozen_while_moving")
    except (ValueError, OSError, KeyError, TypeError) as error:
        result["flags"].append("label_integrity")
        result["label_error"] = str(error)
    n, samples, rate = (
        result["decoded_video_frames"],
        result["decoded_audio_samples_per_channel"],
        result["audio_sample_rate"],
    )
    if n is not None and samples is not None and rate:
        delta = samples / rate - n / config["fps"]
        result["audio_video_duration_delta"] = delta
        if abs(delta) > max(config["audio_duration_tolerance"], 1 / rate):
            result["flags"].append("audio_video_duration")

    if result["audio_start_time"] is not None and result["video_start_time"] is not None:
        delta = result["audio_start_time"] - result["video_start_time"]
        result["audio_video_start_delta"] = delta
        if abs(delta) > config["audio_duration_tolerance"]:
            result["flags"].append("audio_video_start")

    result["flags"] = sorted(set(result["flags"]))
    return result, thumbs


def compare_povs(results, thumbnails, config):
    """Flag player views that remain almost identical at the same demo moments."""
    from itertools import combinations

    for left, right in combinations(results, 2):
        # Captures can start one tick apart; compare frames no more than 1/64 second apart.
        a = {tick - tick % 2: image for tick, image in thumbnails[left["pov_id"]].items()}
        b = {tick - tick % 2: image for tick, image in thumbnails[right["pov_id"]].items()}
        first_tick = max(left["frame0_tick"], right["frame0_tick"])
        first_tick -= first_tick % 2
        ticks = sorted(a.keys() & b.keys())
        ticks = [t for t in ticks if t >= first_tick + 128]
        if not ticks:
            continue

        chosen = np.unique(np.linspace(0, len(ticks) - 1, min(len(ticks), config["comparison_frames"])).astype(int))
        scores = []
        for i in chosen:
            t = ticks[i]

            # Compare the upper-middle view, avoiding on-screen labels and most of the held weapon.
            h, w = a[t].shape
            x = a[t][h // 5 : h * 3 // 5, w // 4 : w * 3 // 4]
            y = b[t][h // 5 : h * 3 // 5, w // 4 : w * 3 // 4]
            if min(float(x.std()), float(y.std())) < 3:
                continue  # Blank or flashed frames cannot confirm that two POVs are duplicates.

            scores.append(float(np.abs(x.astype(np.int16) - y.astype(np.int16)).mean()))
        fraction = (
            float(np.mean(np.array(scores) <= config["duplicate_difference"])) if scores else 0
        )
        for row, other in [(left, right), (right, left)]:
            row["duplicate_comparisons"].append(
                dict(
                    pov_id=other["pov_id"],
                    samples=len(scores),
                    matching_fraction=fraction,
                    mean_difference=float(np.mean(scores)) if scores else None,
                )
            )
            if (
                len(scores) >= config["duplicate_min_samples"]
                and fraction >= config["duplicate_fraction"]
            ):
                row["flags"].append("duplicate_pov")
                row["duplicate_pov_ids"].append(other["pov_id"])


def check_round(clips, config, decoder="cpu", expected_povs=None, *, labels=None, on_clip_checked=None):
    """Check the round’s clips and compare their player views."""
    results, thumbnails = [], {}
    for folder, clip_metadata in clips:
        result, thumbs = check_clip(folder, clip_metadata, config, decoder, labels=labels)
        results.append(result)
        thumbnails[result["pov_id"]] = thumbs
        if on_clip_checked is not None:
            on_clip_checked(len(results))

    compare_povs(results, thumbnails, config)
    actual = {r["pov_id"] for r in results if not r["missing_files"]}
    complete = actual == set(expected_povs) if expected_povs is not None else False
    for row in results:
        comparisons = row["duplicate_comparisons"]
        row["duplicate_check_status"] = (
            "suspected_duplicate"
            if row["duplicate_pov_ids"]
            else "compared"
            if any(c["samples"] >= config["duplicate_min_samples"] for c in comparisons)
            else "insufficient_overlap"
        )
        if not complete:
            row["flags"].append("incomplete_round")

        row["round_complete"] = complete
        row["flags"] = sorted(set(row["flags"]))
        row["included"] = not row["flags"]
    return results, thumbnails
