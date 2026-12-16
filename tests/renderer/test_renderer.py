"""Native encoding configuration, publication, and interruption/resume contracts."""

import json
import os
import runpy
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import yaml
from renderer import cs2
from renderer.render import DEFAULT_CONFIG, Clip, CS2DemoRenderer
from renderer.utils import get_clip_path


def native_capture(folder, frames=3):
    raw = folder / "raw"
    sequence = raw / "1-sequence"
    sequence.mkdir(parents=True)

    header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 256, 144, 32, 0x28)
    for i in range(frames + 1):
        (sequence / f"clip{i:08d}.tga").write_bytes(
            header + bytes([180, 80, 20, 255]) * (256 * 144)
        )

    pcm = np.random.default_rng(42).integers(
        -1000, 1000, (round(frames * 48000 / 32), 2), dtype=np.int16
    )
    wav = sequence / "clip.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(pcm.tobytes())

    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config["video"].update(width=256, height=144)
    job = dict(frames=frames, start_tick=600, pov_idx="0", config=config)

    args = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-framerate",
        "32",
        "-i",
        str(sequence / "clip%08d.tga"),
        "-i",
        str(wav),
        "-vcodec",
        "h264_nvenc",
        "-acodec",
        "flac",
        "-b:a",
        "256K",
    ]
    args += ["-frames:v", str(frames), "-an", "-pix_fmt", "yuv420p", str(raw / "video.mp4")]
    with patch.dict(os.environ, FLAC_COMPRESSION="5"):
        cs2.encode_audio(wav, raw / "audio.flac", frames)
    subprocess.run(args, check=True, capture_output=True)

    game = folder / "game"
    log = game / "bin/linuxsteamrt64/csdm.log"
    log.parent.mkdir(parents=True)
    log.write_text(
        f"[601] Executing: startmovie clip\n[{601 + 2 * (frames + 1)}] Executing: endmovie\n"
    )

    return raw, game, job


class RendererTests(unittest.TestCase):
    def test_local_cli_renders_selected_rounds(self):
        script = Path(__file__).resolve().parents[2] / "scripts/renderer/render_dataset.py"
        demo = self.root / "demo.dem"
        demo.write_bytes(b"demo")
        clips = [Clip(demo_path=demo, match_id="a" * 10, map_name="de_dust2", team_side="T",
                      round_idx=r, pov_idx=0, player_slot=1, start_tick=600, end_tick=606)
                 for r in (3, 7)]
        manifest = self.root / "manifest.parquet"
        pd.DataFrame([dict(demo_path=str(demo), map="de_dust2", match_id="a" * 10)]).to_parquet(manifest)
        for selected_round, expected, output in ((None, [3, 7], self.root / "output"), (7, [7], None)):
            with self.subTest(selected_round=selected_round):
                renderer = Mock()
                renderer.get_player_clips.return_value = clips
                argv = [str(script), "--manifest", str(manifest)]
                if output is not None:
                    argv += ["--output", str(output)]
                if selected_round is not None:
                    argv += ["--round", str(selected_round)]
                with (patch("sys.argv", argv), patch("renderer.render.CS2DemoRenderer", return_value=renderer),
                      patch("builtins.print")):
                    runpy.run_path(str(script), run_name="__main__")
                renderer.render_clips.assert_called_once()
                self.assertEqual(renderer.render_clips.call_args.kwargs["output_path"], output if output is not None else Path("datasets/counterstrike"))
                self.assertEqual(renderer.generate_match_metadata.call_args.kwargs["output_path"], renderer.render_clips.call_args.kwargs["output_path"])
                self.assertEqual([clip.round_idx for clip in renderer.render_clips.call_args.kwargs["clips"]], expected)
                renderer.close.assert_not_called()

    def test_output_root_keeps_same_round_and_pov_separate_across_matches(self):
        clips = [Clip(demo_path=self.root / f"{match}.dem", match_id=match, map_name="de_dust2",
                      team_side="T", round_idx=1, pov_idx=0, player_slot=1,
                      start_tick=600, end_tick=606) for match in ("aaaaaaaaaa", "bbbbbbbbbb")]
        output_root = self.root / "output"
        for clip in clips:
            self.assertEqual(clip.clip_path, Path(f"map=de_dust2/match={clip.match_id}/round=001/pov=00"))
            self.assertNotIn("video_path", clip.to_dict())
            self.assertNotIn("audio_path", clip.to_dict())
            target = output_root / clip.clip_path
            target.mkdir(parents=True)
            (target / "metadata.json").write_text(json.dumps(dict(match_id=clip.match_id)))

        renderer = CS2DemoRenderer()
        results = []
        for clip in clips:
            results.extend(renderer.render_clips([clip], output_root))
        self.assertEqual([path for path, _ in results], [output_root / clip.clip_path for clip in clips])
        self.assertEqual([row["match_id"] for _, row in results], [clip.match_id for clip in clips])

    def test_game_build_uses_installed_versions(self):
        game = self.root / "game"
        (game / "csgo").mkdir(parents=True)
        (game / "csgo/steam.inf").write_text("PatchVersion=1.41.9.0\nSourceRevision=11106093\n")
        steam = self.root / "steam"
        (steam / "steamapps").mkdir(parents=True)
        (steam / "steamapps/appmanifest_730.acf").write_text('"buildid" "22627914"')
        with patch.dict(os.environ, STEAM_ROOT=str(steam)):
            self.assertEqual(cs2.game_build(game), dict(patch_version="1.41.9.0", steam_build_id="22627914", source_revision="11106093"))

    @patch("renderer.render.get_match_path", return_value=Path("map=de_dust2/match=aaaaaaaaaa"))
    def test_failed_capture_replaces_worker_for_retry(self, match_path):
        from renderer import container

        failed = Mock(closed=False)
        failed.render_clips.side_effect = RuntimeError("capture failed")
        video, audio = self.root / "video.mp4", self.root / "audio.flac"
        video.write_bytes(b"video")
        audio.write_bytes(b"audio")
        replacement = self.capture_worker(video, audio)
        renderer = CS2DemoRenderer()
        renderer.config["capture_poses"] = False  # This fixture contains only video and audio.
        clip = Clip(demo_path=self.root / "demo.dem", match_id="a" * 10, map_name="de_dust2",
                    team_side="T", round_idx=0, pov_idx=0, player_slot=1, start_tick=600, end_tick=606)
        with patch.object(container, "CaptureWorker", side_effect=[failed, replacement]):
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                renderer.render_clips([clip], self.root / "output")
            failed.close.assert_called_once()
            results = renderer.render_clips([clip], self.root / "output")
            self.assertEqual(results[0][1]["status"], "complete")
            replacement.render_clips.assert_called_once()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        count = patch("renderer.container.ContainerManager._container_count", return_value=1)
        count.start()
        self.addCleanup(count.stop)

    def capture_worker(self, video, audio, capture_metadata=None):
        """Use the real worker file writing with captured media supplied by the test."""
        from renderer.container import CaptureWorker

        worker = CaptureWorker.__new__(CaptureWorker)
        worker.interrupted = Event()
        worker.folder = self.root / "capture-worker"
        settings = (capture_metadata or {}).get("configured_video_settings", {})
        worker._prepare_capture = Mock(return_value=(self.root / "demo.dem", settings))
        worker.close = Mock()
        worker._save_shader_cache = Mock(return_value=False)

        def capture(request):
            rows = []
            for job in request["jobs"]:
                target = worker.folder / "artifacts" / get_clip_path(job["round_idx"] - 1, int(job["pov_idx"]))
                target.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(video, target / "rgb.mp4")
                shutil.copyfile(audio, target / "audio.flac")
                row = dict(capture_metadata or dict(frame0_tick=601, capture_end_tick=609), profiling={})
                (target / "timing.json").write_text(json.dumps(row))
                rows.append(row)
            (worker.folder / "result.json").write_text(json.dumps({"clips": rows}))

        worker._send_capture_request = Mock(side_effect=capture)
        worker.render_clips = Mock(wraps=worker.render_clips)
        return worker

    def test_audio_trims_real_tail_but_rejects_missing_samples(self):
        frames, rate = 96, 44100
        expected = round(frames * rate / 32)
        for tail in (-5958, -1524, -63, 0, rate // 2):
            with self.subTest(tail=tail), patch.dict(os.environ, FLAC_COMPRESSION="5"):
                pcm = np.random.default_rng(42).integers(-1000, 1000, (expected + tail, 2), dtype=np.int16)
                source = self.root / "source.wav"
                with wave.open(str(source), "wb") as audio:
                    audio.setparams((2, 2, rate, 0, "NONE", "not compressed"))
                    audio.writeframes(pcm.tobytes())

                if tail < 0:
                    with self.assertRaisesRegex(ValueError, "Audio duration mismatch"):
                        cs2.encode_audio(source, self.root / "audio.flac", frames)
                else:
                    info = cs2.encode_audio(source, self.root / "audio.flac", frames)
                    self.assertEqual(info["samples"], expected)

                    # Check lossless trimming here without decoding every production clip again.
                    command = ["ffmpeg", "-v", "error", "-i", str(self.root / "audio.flac"), "-f", "s16le", "-"]
                    decoded = subprocess.run(command, check=True, capture_output=True).stdout
                    self.assertEqual(decoded, pcm[:expected].tobytes())

    def test_audio_rejects_samples_lost_inside_the_recording_tail(self):
        source = self.root / "short.wav"
        with wave.open(str(source), "wb") as audio:
            audio.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(round(3.2 * 44100) * 4))
        with self.assertRaisesRegex(ValueError, "Audio duration mismatch"):
            cs2.encode_audio(source, self.root / "audio.flac", 96, fps=32, recorded_ticks=224)

    def test_eof_audio_repairs_unfinished_header_without_padding(self):
        frames, rate = 32, 48000
        for count in (rate - 1, rate * 3):
            source = self.root / "unfinished.wav"
            with wave.open(str(source), "wb") as audio:
                audio.setparams((2, 2, rate, 0, "NONE", "not compressed"))
                audio.writeframes(bytes(count * 4))
            with source.open("r+b") as stream:
                stream.seek(4)
                stream.write(bytes(4))
                stream.seek(40)
                stream.write(bytes(4))
            with patch.dict(os.environ, FLAC_COMPRESSION="5"):
                if count < rate:
                    with self.assertRaisesRegex(ValueError, "Audio duration mismatch"):
                        cs2.encode_audio(source, self.root / "audio.flac", frames, allow_long_tail=True)
                else:
                    info = cs2.encode_audio(source, self.root / "audio.flac", frames, allow_long_tail=True)
                    self.assertEqual(info["samples"], rate)

    @patch("renderer.render.get_match_path", return_value=Path("map=de_dust2/match=aaaaaaaaaa"))
    def test_batch_saves_media_and_closes_failed_worker(self, match_path):
        from renderer import container

        raw = self.root / "raw"
        raw.mkdir()
        # Saving needs only the captured bytes; it must not try to decode them.
        (raw / "video.mp4").write_bytes(b"captured video")
        (raw / "audio.flac").write_bytes(b"captured audio")
        renderer = CS2DemoRenderer()
        renderer.config["capture_poses"] = False  # This fixture contains only video and audio.
        clips = [Clip(demo_path=self.root / "demo.dem", match_id="a" * 10, demo_sha256="a" * 64,
                      map_name="de_dust2", team_side="T", round_idx=0, pov_idx=p,
                      player_slot=p + 1, start_tick=600, end_tick=606) for p in range(2)]

        worker = self.capture_worker(raw / "video.mp4", raw / "audio.flac")
        with patch.object(container, "CaptureWorker", return_value=worker):
            results = renderer.render_clips(clips, self.root / "output")
            rows = [metadata for _, metadata in results]
            self.assertEqual([path for path, _ in results], [(self.root / "output" / clip.clip_path).resolve() for clip in clips])
            self.assertEqual([row["frames"] for row in rows], [3, 3])
            for clip in clips:
                self.assertEqual({path.name for path in (self.root / "output" / clip.clip_path).iterdir()}, {"rgb.mp4", "audio.flac", "metadata.json"})
                self.assertEqual((self.root / "output" / clip.clip_path / "rgb.mp4").read_bytes(), b"captured video")
                self.assertEqual((self.root / "output" / clip.clip_path / "audio.flac").read_bytes(), b"captured audio")
            worker.close.assert_called_once()
            # A repeated request returns the existing clips without calling capture again.
            self.assertEqual(renderer.render_clips(clips, self.root / "output"), results)
            self.assertEqual(worker.render_clips.call_count, 2)
            shutil.rmtree(self.root / "output" / clips[1].clip_path)
            resumed = renderer.render_clips(clips, self.root / "output")
            self.assertEqual(worker.render_clips.call_args.args[1], [clips[1]])
            self.assertEqual(resumed[0], results[0])
            self.assertEqual([metadata["clip_id"] for _, metadata in resumed], [clip.key for clip in clips])
            worker.render_clips.side_effect = RuntimeError("capture failed")
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                renderer.render_clips(clips, self.root / "retry")
            self.assertEqual(worker.close.call_count, 3)

    def test_capture_worker_writes_requested_output_paths(self):
        from renderer.container import CaptureWorker

        worker = CaptureWorker.__new__(CaptureWorker)
        worker.interrupted = Event()
        worker.folder = self.root / "worker"
        clips = [Clip(demo_path=self.root / "demo.dem", match_id="a" * 10, map_name="de_dust2",
                      team_side="T", round_idx=i, pov_idx=0, player_slot=1, start_tick=600, end_tick=606) for i in range(2)]
        outputs = [self.root / "first", self.root / "second"]
        for index, clip in enumerate(clips):
            source = worker.folder / "artifacts" / get_clip_path(clip.round_idx, clip.pov_idx)
            source.mkdir(parents=True)
            (source / "rgb.mp4").write_bytes(f"video-{index}".encode())
            (source / "audio.flac").write_bytes(f"audio-{index}".encode())
            (source / "timing.json").write_text(json.dumps(dict(profiling={})))
        worker._prepare_capture = Mock(return_value=(self.root / "demo.dem", {}))
        worker._clip_job = Mock(return_value={})
        worker._send_capture_request = Mock()
        (worker.folder / "result.json").write_text(json.dumps({"clips": [{} for _ in clips]}))

        config = {"video": {"width": 1280, "height": 720}}
        cache_ready = []
        completed = worker.render_clips(self.root / "demo.dem", clips, outputs, config, on_complete=lambda _: cache_ready.append(worker.has_captured))
        self.assertEqual(cache_ready, [True, True])
        self.assertEqual([path for path, _ in completed], outputs)
        for index, output in enumerate(outputs):
            self.assertEqual((output / "rgb.mp4").read_bytes(), f"video-{index}".encode())
            self.assertEqual((output / "audio.flac").read_bytes(), f"audio-{index}".encode())
            self.assertEqual(sorted(path.name for path in output.iterdir()), ["audio.flac", "metadata.json", "rgb.mp4"])
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata, completed[index][1])
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(metadata["render_config"], config)
            self.assertEqual(metadata["video_bytes"], len(f"video-{index}"))

        source = worker.folder / "artifacts" / get_clip_path(clips[0].round_idx, clips[0].pov_idx)
        source.mkdir(parents=True)
        (source / "rgb.mp4").write_bytes(b"video-0")
        (source / "audio.flac").write_bytes(b"audio-0")
        (source / "timing.json").write_text(json.dumps(dict(profiling={})))
        (worker.folder / "result.json").write_text(json.dumps({"clips": [{}]}))
        single = self.root / "single"
        worker.render_clips(self.root / "demo.dem", [clips[0]], [single], config)
        self.assertEqual((single / "rgb.mp4").read_bytes(), b"video-0")
        self.assertEqual(sorted(path.name for path in single.iterdir()), ["audio.flac", "metadata.json", "rgb.mp4"])

    def test_configured_video_settings_are_written_before_capture(self):
        from renderer.container import CaptureWorker

        config = yaml.safe_load(DEFAULT_CONFIG.read_text())
        settings = config["game"]["video_settings"]
        original = "\n".join(f'"{key}" "3"' for key in settings) + '\n"setting.defaultres" "1280"\n"setting.defaultresheight" "720"\n'
        shared = self.root / "shared_video.txt"
        shared.write_text(original)
        video = self.root / "steam/userdata/123/730/local/cfg/cs2_video.txt"
        video.parent.mkdir(parents=True)
        video.write_text(original)
        (self.root / "input").mkdir()
        (self.root / "artifacts").mkdir()
        demo = self.root / "demo.dem"
        demo.write_bytes(b"demo")

        worker = CaptureWorker.__new__(CaptureWorker)
        worker.interrupted = Event()
        worker.folder, worker.config = self.root, config
        worker._check_container = Mock(side_effect=RuntimeError("capture not started in test"))
        clip = Mock(demo_sha256="a" * 64, round_idx=1, pov_idx=0, player_slot=1, start_tick=600, end_tick=606, fps=32)
        with self.assertRaisesRegex(RuntimeError, "capture not started in test"):
            worker.render_clips(demo, [clip], [self.root], config)

        for key, value in settings.items():
            self.assertIn(f'"{key}" "{value}"', video.read_text())
        self.assertIn('"setting.defaultres" "1280"', video.read_text())
        self.assertEqual(shared.read_text(), original)
        self.assertTrue((self.root / "job.json").exists())

        # A fresh Steam account has no video file; seed it for the actual GPU.
        video.unlink()
        account = self.root / "steam/userdata/123/config/localconfig.vdf"
        account.parent.mkdir(parents=True)
        account.touch()
        with patch("subprocess.check_output", return_value="0x26B910DE"), self.assertRaisesRegex(RuntimeError, "capture not started in test"):
            worker.render_clips(demo, [clip], [self.root], config)
        self.assertRegex(video.read_text(), r'"VendorID"\s+"4318"')
        self.assertRegex(video.read_text(), r'"DeviceID"\s+"9913"')
        for key, value in settings.items():
            self.assertRegex(video.read_text(), rf'"{key}"\s+"{value}"')



    def test_capture_worker_rejects_missing_results_before_copying_media(self):
        from renderer.container import CaptureWorker

        worker = CaptureWorker.__new__(CaptureWorker)
        worker.interrupted = Event()
        worker._prepare_capture = Mock(return_value=(self.root / "demo.dem", {}))
        worker.folder = self.root / "worker"
        worker.folder.mkdir()
        (worker.folder / "result.json").write_text(json.dumps({"clips": []}))
        worker._send_capture_request = Mock()
        clip = Clip(demo_path=self.root / "demo.dem", match_id="a" * 10, map_name="de_dust2",
                    team_side="T", round_idx=0, pov_idx=0, player_slot=1, start_tick=600, end_tick=606)
        output = self.root / "output"
        with self.assertRaisesRegex(ValueError, "wrong number of clips"):
            worker.render_clips(clip.demo_path, [clip], [output], {})
        self.assertFalse(output.exists())

    def test_capture_rejects_missing_frames_and_trims_only_preroll(self):
        for prefix in range(6):
            offset, selected = cs2.select_frames(list(range(100, 110 + prefix)), 10)
            self.assertEqual(offset, prefix)
            self.assertEqual(selected, list(range(100 + prefix, 110 + prefix)))
        for indices in ([1, 2], list(range(20)), [1, 2, 4]):
            with self.assertRaises(ValueError):
                cs2.select_frames(indices, 3)

    def test_capture_boundaries_follow_executed_ticks(self):
        job = dict(start_tick=600, frames=3, fps=32)
        for start, end, valid in ((600, 608, True), (601, 609, True), (599, 607, False), (602, 610, False), (601, 611, False)):
            with self.subTest(start=start, end=end):
                log = f"[{start}] Executing: startmovie audio wav\n[{end}] Executing: cs2vulkan_capture_gate_off\n"
                if valid:
                    timing = cs2.capture_timing(log, job)
                    self.assertEqual(timing, dict(frame0_tick=start, capture_start_tick=start, capture_end_tick=end))
                else:
                    with self.assertRaisesRegex(ValueError, "Recording start or stop tick"):
                        cs2.capture_timing(log, job)
