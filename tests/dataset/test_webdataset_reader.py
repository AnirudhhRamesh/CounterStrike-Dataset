"""Check sample pairing without launching CS2."""

import json
import shutil
import tarfile
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import av
import numpy as np
import pandas as pd
from dataset.cs2_dataset import CounterStrikeDataset
from dataset.labels.actions_states import ACTIONS_DTYPE, STATE_DTYPE


class ReaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

        self.actions = np.zeros(3, dtype=ACTIONS_DTYPE)
        self.states = np.zeros(3, dtype=STATE_DTYPE)
        self.actions["tick"] = self.states["tick"] = [100, 102, 104]
        self.actions["buttons"] = [1, 1 << 7, 1 << 4]
        self.actions["delta_yaw"] = [1, 2, 4]
        self.actions["weapon_select"] = [7, 0, 43]
        self.states["player_alive"] = [1, 1, 0]

        self.rows = pd.DataFrame(
            [dict(sample_key="clip", frames=3, fps=32, frame_tick_stride=2, frame0_tick=100)]
        )
        np.save(self.root / "clip.actions.npy", self.actions, allow_pickle=False)
        np.save(self.root / "clip.states.npy", self.states, allow_pickle=False)

        with av.open(str(self.root / "clip.mp4"), "w") as output:
            stream = output.add_stream("libx264", rate=32)
            stream.width, stream.height = 32, 16
            stream.pix_fmt = "yuv420p"
            for i in range(3):
                image = np.full((16, 32, 3), i * 80, dtype=np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                    output.mux(packet)

            for packet in stream.encode():
                output.mux(packet)

        self._write_shard()

    def _write_shard(self):
        with tarfile.open(self.root / "shard-000000.tar", "w") as archive:
            for row in self.rows.to_dict("records"):
                key = row["sample_key"]
                for suffix, source in (("rgb.mp4", "clip.mp4"), ("actions.npy", "clip.actions.npy"),
                                       ("states.npy", "clip.states.npy")):
                    archive.add(self.root / source, arcname=f"{key}.{suffix}")
                metadata = self.root / "metadata.json"
                metadata.write_text(json.dumps(row))
                archive.add(metadata, arcname=f"{key}.metadata.json")
                audio = self.root / "audio.flac"
                audio.write_bytes(b"audio payload is not decoded by RGB reader")
                archive.add(audio, arcname=f"{key}.audio.flac")

    def test_actions_and_states_can_be_read_separately(self):
        dataset = CounterStrikeDataset(self.root)
        row = next(dataset.clips.itertuples())
        np.testing.assert_array_equal(dataset.read_actions(row), self.actions)
        np.testing.assert_array_equal(dataset.read_states(row), self.states)

        self.states["tick"][1] += 1
        np.save(self.root / "clip.states.npy", self.states, allow_pickle=False)
        self._write_shard()
        dataset = CounterStrikeDataset(self.root)
        row = next(dataset.clips.itertuples())
        np.testing.assert_array_equal(dataset.read_actions(row), self.actions)
        with self.assertRaisesRegex(ValueError, "Misaligned labels"):
            dataset.read_states(row)

    def test_windows_match_sequential_decode_and_keep_labels(self):
        dataset = CounterStrikeDataset(self.root, sequence_length=2)
        samples = list(dataset)

        self.assertEqual(len(dataset), 2)
        for index in [1, 0, 1]:
            sample = dataset[index]
            np.testing.assert_array_equal(sample["rgb"], samples[index]["rgb"])
            self.assertEqual(sample["rgb"].shape, (2, 3, 16, 32))
            np.testing.assert_array_equal(
                sample["actions"]["tick"], [100 + 2 * index, 102 + 2 * index]
            )
            np.testing.assert_array_equal(sample["states"]["tick"], sample["actions"]["tick"])
            self.assertEqual(sample["actions"]["buttons"].shape, (2, 12))
            self.assertEqual(sample["states"]["inventory_ids"].shape, (2, 16))
            np.testing.assert_array_equal(
                sample["actions"]["delta_yaw"], self.actions["delta_yaw"][index : index + 2]
            )
            np.testing.assert_array_equal(
                sample["actions"]["weapon_select"],
                self.actions["weapon_select"][index : index + 2],
            )
            np.testing.assert_array_equal(
                sample["states"]["player_alive"], self.states["player_alive"][index : index + 2]
            )
            self.assertTrue(sample["actions"]["buttons"][0, [0, 7][index]])

        with self.assertRaises(IndexError):
            dataset[2]

    def test_read_window_by_key_with_a_different_length(self):
        dataset = CounterStrikeDataset(self.root, sequence_length=1)
        window = dataset.read_window("clip", start_frame=1, num_frames=2)

        np.testing.assert_array_equal(window["frame_indices"], [1, 2])
        np.testing.assert_array_equal(window["actions"]["tick"], [102, 104])
        np.testing.assert_array_equal(window["states"]["tick"], [102, 104])
        np.testing.assert_array_equal(window["rgb"], np.concatenate([dataset[1]["rgb"], dataset[2]["rgb"]]))

        with self.assertRaisesRegex(ValueError, "outside clip"):
            dataset.read_window("clip", start_frame=2, num_frames=2)
        with self.assertRaisesRegex(ValueError, "Unknown clip key"):
            dataset.read_window("missing")

    def test_load_samples_selects_actions_without_opening_video(self):
        dataset = CounterStrikeDataset(self.root)
        clips = pd.DataFrame([dict(sample_key="clip", start_frame=1, num_frames=2)])
        with patch.object(dataset, "_open_video", side_effect=AssertionError("Video should not be opened")):
            sample, = dataset.load_samples(clips, modalities=("actions",))

        self.assertEqual(set(sample), {"sample_key", "frame_indices", "ticks", "fps", "actions"})
        np.testing.assert_array_equal(sample["ticks"], [102, 104])
        np.testing.assert_array_equal(sample["actions"]["tick"], sample["ticks"])
        np.testing.assert_array_equal(sample["actions"]["delta_yaw"], [2, 4])

    def test_full_clip_chunks_keep_the_final_short_window(self):
        dataset = CounterStrikeDataset(self.root)
        chunks = list(dataset.iter_clip("clip", chunk_frames=2))
        self.assertEqual([len(chunk["rgb"]) for chunk in chunks], [2, 1])
        np.testing.assert_array_equal(np.concatenate([chunk["ticks"] for chunk in chunks]), [100, 102, 104])

    def test_round_windows_follow_demo_ticks_and_pad_missing_frames(self):
        dataset = CounterStrikeDataset(self.root)
        dataset.clips = pd.DataFrame([
            dict(sample_key=f"pov{pov}", match_id="match", round_idx=1, pov_idx=pov, player_id=pov,
                 team_side="T" if pov < 5 else "CT", frames=3, frame0_tick=102 if pov == 0 else 100,
                 fps=32, frame_tick_stride=2)
            for pov in range(10)
        ])

        def read(row, start, length):
            ticks = row.frame0_tick + (start + np.arange(length)) * 2
            return dict(rgb=np.ones((length, 3, 2, 2), dtype=np.uint8), frame_indices=start + np.arange(length),
                        actions={"tick": ticks}, states={"tick": ticks})

        with patch.object(dataset, "_read_window", side_effect=read):
            sample = dataset.read_round("match", 1, num_frames=4)
        np.testing.assert_array_equal(sample["ticks"], [100, 102, 104, 106])
        np.testing.assert_array_equal(sample["pov_ids"], [5, 6, 7, 8, 9, 0, 1, 2, 3, 4])
        np.testing.assert_array_equal(sample["valid_frames"][0], [True, True, True, False])
        np.testing.assert_array_equal(sample["valid_frames"][5], [False, True, True, True])
        np.testing.assert_array_equal(sample["frame_indices"][5], [-1, 0, 1, 2])
        np.testing.assert_array_equal(sample["actions"]["tick"][5, 1:], [102, 104, 106])
        self.assertFalse(sample["rgb"][5, 0].any())

    def test_clip_boundaries_stride_and_selection(self):
        manifest = self.rows.copy()
        second = manifest.copy()
        second["sample_key"] = "second"
        self.rows = pd.concat([manifest, second])
        self._write_shard()

        dataset = CounterStrikeDataset(self.root, sequence_length=2, stride=2)
        self.assertEqual(len(dataset), 2)  # One window per clip; never joins two POVs.

        selected = CounterStrikeDataset(self.root, keys=["clip"])
        self.assertEqual(len(selected), 3)
        self.assertEqual(len(CounterStrikeDataset(self.root, sequence_length=4)), 0)

        with self.assertRaisesRegex(ValueError, "Unknown clip"):
            CounterStrikeDataset(self.root, keys=["missing"])

    def test_single_shard_and_duplicate_clip_rejection(self):
        shard = self.root / "shard-000000.tar"
        self.assertEqual(len(CounterStrikeDataset(shard)), 3)
        shutil.copyfile(shard, self.root / "shard-000001.tar")
        with self.assertRaisesRegex(ValueError, "Duplicate clip keys"):
            CounterStrikeDataset(self.root)

    def test_incomplete_shard_sample_is_rejected(self):
        with tarfile.open(self.root / "shard-000000.tar", "w") as archive:
            archive.add(self.root / "clip.mp4", arcname="clip.rgb.mp4")
        with self.assertRaisesRegex(ValueError, "Incomplete shard sample"):
            CounterStrikeDataset(self.root)

    def test_label_and_video_mismatches_are_rejected(self):
        self.actions["tick"][1] += 1
        np.save(self.root / "clip.actions.npy", self.actions, allow_pickle=False)

        self._write_shard()
        with self.assertRaisesRegex(ValueError, "Misaligned labels"):
            CounterStrikeDataset(self.root)[0]

        self.actions["tick"][1] -= 1
        for count in [2, 4]:
            np.save(self.root / "clip.actions.npy", np.resize(self.actions, count), allow_pickle=False)
            np.save(self.root / "clip.states.npy", np.resize(self.states, count), allow_pickle=False)
            self._write_shard()
            with self.assertRaisesRegex(ValueError, "Misaligned labels"):
                list(CounterStrikeDataset(self.root))

        manifest = self.rows.copy()
        manifest["frames"] = 4
        self.rows = manifest
        actions = np.resize(self.actions, 4)
        states = np.resize(self.states, 4)
        actions["tick"] = states["tick"] = [100, 102, 104, 106]
        np.save(self.root / "clip.actions.npy", actions, allow_pickle=False)
        np.save(self.root / "clip.states.npy", states, allow_pickle=False)

        self._write_shard()
        with self.assertRaisesRegex(ValueError, "Video ended before the requested window"):
            CounterStrikeDataset(self.root)[-1]
        with self.assertRaisesRegex(ValueError, "Video ended before all label records"):
            list(CounterStrikeDataset(self.root))

    def test_opening_video_does_not_read_header_frame_count(self):
        class Stream:
            average_rate = 32

            @property
            def frames(self):
                raise AssertionError("MP4 header frame counts must not be used")

        dataset = CounterStrikeDataset(self.root)
        video = SimpleNamespace(streams=SimpleNamespace(video=[Stream()]), close=Mock())
        with patch("dataset.cs2_dataset.av.open", return_value=video):
            self.assertIs(dataset._open_video(dataset.clips.iloc[0]), video)
        video.close.assert_not_called()

    @unittest.skipUnless(find_spec("torch"), "Training environment supplies PyTorch")
    def test_default_training_collation_with_workers(self):
        import torch
        from torch.utils.data import DataLoader

        dataset = CounterStrikeDataset(self.root, sequence_length=2)
        loader = DataLoader(dataset, batch_size=2, num_workers=2, multiprocessing_context="spawn")
        batch = next(iter(loader))

        self.assertEqual(batch["rgb"].shape, (2, 2, 3, 16, 32))
        self.assertEqual(batch["rgb"].dtype, torch.uint8)
        self.assertEqual(batch["actions"]["buttons"].shape, (2, 2, 12))
        np.testing.assert_array_equal(batch["actions"]["tick"], [[100, 102], [102, 104]])
        self.assertEqual(batch["states"]["inventory_ids"].shape, (2, 2, 16))
