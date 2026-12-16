"""Check depth decoding and the postprocessing integration."""

from fractions import Fraction

import av
import numpy as np
import pytest

from dataset.postprocessing.verification.depth import check_depth
from dataset.postprocessing.verification import media


def write_depth(path, values, dtype=np.uint16):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=32)
        stream.width = stream.height = 16
        stream.pix_fmt = "gray16le" if dtype == np.uint16 else "gray"
        for index, value in enumerate(values):
            frame = av.VideoFrame.from_ndarray(np.full((16, 16), value, dtype=dtype), format=stream.pix_fmt)
            frame.pts = index
            frame.time_base = Fraction(1, 32)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def metadata(frames):
    return dict(frames=frames, frame0_tick=100, frame_tick_stride=2, fps=32, width=16, height=16)


def test_missing_optional_depth(tmp_path):
    metrics, flags = check_depth(tmp_path / "missing.mkv", metadata(3), {"fps": 32})
    assert not metrics["depth_present"]
    assert not flags


def test_maximum_value_flash(tmp_path):
    path = tmp_path / "depth.mkv"
    write_depth(path, [20000, 21000, 65535, 22000, 23000])
    metrics, flags = check_depth(path, metadata(5), {"fps": 32})
    assert metrics["depth_decode_complete"]
    assert metrics["decoded_depth_frames"] == 5
    assert metrics["depth_clear_spike_frames"] == [2]
    assert "depth_clear_spike" in flags
    assert next(row for row in metrics["depth_review_frames"] if row["clear_spike"])["tick"] == 104


def test_normal_depth_and_sky_transition(tmp_path):
    path = tmp_path / "depth.mkv"
    write_depth(path, [20000, 21000, 65535, 65535, 65535])
    metrics, flags = check_depth(path, metadata(5), {"fps": 32})
    assert not flags
    assert not metrics["depth_clear_spike_frames"]
    assert metrics["depth_review_frames"]


def test_gradual_change_is_not_flagged(tmp_path):
    path = tmp_path / "depth.mkv"
    write_depth(path, [20000, 20100, 20200, 20300])
    metrics, flags = check_depth(path, metadata(4), {"fps": 32})
    assert not flags
    assert not metrics["depth_review_frames"]


def test_wrong_count_and_dimensions(tmp_path):
    path = tmp_path / "depth.mkv"
    write_depth(path, [20000, 21000])
    info = dict(metadata(3), width=32)
    _, flags = check_depth(path, info, {"fps": 32})
    assert "depth_frame_count" in flags
    assert "depth_dimensions" in flags


def test_corrupt_depth_is_rejected(tmp_path):
    path = tmp_path / "depth.mkv"
    path.write_bytes(b"not a video")
    metrics, flags = check_depth(path, metadata(3), {"fps": 32})
    assert "depth_decode_error" in flags
    assert metrics["depth_error"]


def test_eight_bit_depth_is_rejected(tmp_path):
    path = tmp_path / "depth.mkv"
    write_depth(path, [100, 110], np.uint8)
    _, flags = check_depth(path, metadata(2), {"fps": 32})
    assert "depth_decode_error" in flags


def test_clip_check_includes_depth(tmp_path, monkeypatch):
    folder = tmp_path / "clip"
    folder.mkdir(parents=True)
    (folder / "rgb.mp4").touch()
    (folder / "audio.flac").touch()
    write_depth(folder / "depth.mkv", [20000, 65535, 20000])
    monkeypatch.setattr(media, "decode_video", lambda *a: (dict(decoded_video_frames=3, detailed_frozen_intervals=[], video_start_time=0), [], {}))
    monkeypatch.setattr(media, "decode_audio", lambda *a: (dict(decoded_audio_samples_per_channel=4500, audio_sample_rate=48000, audio_start_time=0), []))
    info = dict(metadata(3), match_id="test", round_idx=0, pov_idx=0, sample_key="sample")
    result, _ = media.check_clip(folder, info, {"fps": 32, "audio_duration_tolerance": .001}, labels="No fixture labels")
    assert "depth_clear_spike" in result["flags"]
    assert result["depth_clear_spike_frames"] == [1]
