"""Check depth quantization, lossless encoding and the selected RGB frame order."""

from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np
import pyarrow as pa

from renderer.depth import save_depth


class DepthTests(unittest.TestCase):
    def test_quantized_depth_and_rgb_frame_selection(self):
        rng = np.random.default_rng(42)
        values = rng.integers(0, 2**32, (4, 32, 48), dtype="<u4")
        values[1, 0, :5] = [0, 1, 255, 65535, 16777215]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "capture.depth"
            output = Path(directory) / "depth.mkv"
            quantized = np.rint((values & 0xFFFFFF).astype(np.float64) * 65535 / 16777215).astype("<u2")
            with source.open("wb") as raw:
                raw.write(struct.pack("<II", 48, 32))
                for frame, pixels in enumerate(quantized, 100):
                    data = pa.compress(pixels.tobytes(), codec="lz4_raw")
                    raw.write(struct.pack("<QI", frame, len(data)))
                    raw.write(data)

            result = save_depth(source, output, [101, 102, 103], 32)
            decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-f", "rawvideo", "-pix_fmt", "gray16le", "-"], check=True, capture_output=True).stdout
            actual = np.frombuffer(decoded, "<u2").reshape(3, 32, 48)
            np.testing.assert_array_equal(actual, quantized[1:])
            self.assertEqual(result["frames"], 3)
            self.assertEqual(result["divisor"], 65535)
            self.assertEqual((int(actual.min()), int(actual.max())), (0, 65535))

    def test_missing_rgb_frame_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "capture.depth"
            source.write_bytes(struct.pack("<IIQI", 48, 32, 100, 8) + bytes(8))
            with self.assertRaisesRegex(ValueError, "Missing depth sample"):
                save_depth(source, Path(directory) / "depth.mkv", [101], 32)

    def test_truncated_pixels_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "capture.depth"
            source.write_bytes(struct.pack("<IIQI", 48, 32, 100, 100) + bytes(17))
            with self.assertRaisesRegex(ValueError, "Truncated depth frame"):
                save_depth(source, Path(directory) / "depth.mkv", [100], 32)
