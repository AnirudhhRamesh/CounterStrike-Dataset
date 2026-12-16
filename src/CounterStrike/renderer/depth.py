"""Save captured depth as a 16-bit video aligned with RGB."""

from pathlib import Path
import struct
import subprocess

import pyarrow as pa


def save_depth(path, output_path, frame_ids, fps):
    """Save the captured 16-bit depth frames that match the selected RGB frames."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = iter(frame_ids)
    expected = next(selected)
    frames = 0

    with Path(path).open("rb") as source:
        width, height = struct.unpack("<II", source.read(8))
        frame_bytes = width * height * 2
        codec = pa.Codec("lz4_raw")
        command = [
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "gray16le",
            "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-",
            "-c:v", "ffv1", "-level", "3", "-coder", "range_def", "-context", "0",
            "-g", "1", "-threads", "2", "-pix_fmt", "gray16le",
            "-metadata", "DEPTH_ENCODING=D16_UNORM quantized from D24_UNORM; divide by 65535",
            str(output_path),
        ]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            while header := source.read(12):
                frame_id, size = struct.unpack("<QI", header)
                raw = source.read(size)
                if len(raw) != size:
                    raise ValueError("Truncated depth frame")
                if frame_id != expected:
                    continue

                encoder.stdin.write(codec.decompress(raw, decompressed_size=frame_bytes))
                frames += 1
                expected = next(selected, None)
                if expected is None:
                    break

            if expected is not None:
                raise ValueError("Missing depth sample for an RGB frame")
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("Depth video encoding failed")
        finally:
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
            encoder.stdin.close()

    return dict(frames=frames, bytes=output_path.stat().st_size, encoding="D16_UNORM quantized from D24_UNORM; FFV1 lossless", divisor=65535)
