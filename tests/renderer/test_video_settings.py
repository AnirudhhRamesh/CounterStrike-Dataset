"""Check frame timing, audio and labels at configurable capture rates."""

import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import av
import pandas as pd
from renderer import cs2
from renderer.container import CaptureWorker
from renderer.render import CS2DemoRenderer
from renderer.utils import ticks_per_frame


class VideoSettingsTests(unittest.TestCase):
    def test_rendering_does_not_require_the_demo_parser(self):
        subprocess.run([sys.executable, '-c', "import sys; sys.modules['demoparser2'] = None; import renderer.render"], check=True, capture_output=True)

    def test_music_is_muted_in_startup_and_each_capture(self):
        expected = {"snd_musicvolume 0", "snd_mvp_volume 0", "snd_roundend_volume 0"}
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, CS2_EXTRA_CVARS=""):
            game = Path(temporary)
            (game / 'csgo/cfg').mkdir(parents=True)
            config = cs2.write_config(game, 'capture.cfg').read_text().splitlines()
            self.assertTrue(expected.issubset(config))
            self.assertIn('bind F8 "exec capture.cfg; demo_resume"', config)

        job = dict(start_tick=600, end_tick=612, frames=6, fps=32, player_slot=1)
        sequence = cs2.build_csdm_sequence(job, 'clip.h264', 'audio')
        commands = {row['cmd']: row['tick'] for row in sequence['actions']}
        self.assertTrue(expected.issubset(commands))
        self.assertTrue(all(commands[command] < job['start_tick'] for command in expected))
        self.assertIn('volume 1', commands)

    def test_rates_use_whole_demo_ticks(self):
        for fps, expected in ((16, 4), (32, 2), (64, 1)):
            self.assertEqual(ticks_per_frame(fps), expected)
        for fps in (0, 30, 60, 128, 32.0, True):
            with self.subTest(fps=fps), self.assertRaises(ValueError):
                ticks_per_frame(fps)

    def test_cached_clip_timing_comes_from_render_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            table = root / 'clips.parquet'
            pd.DataFrame([dict(match_id='a'*10, demo_sha256='a'*64, map='de_dust2', team_side='T',
                               round_idx=0, pov_idx=0, player_slot=1, start_tick=600, end_tick=612, round_end_tick=612, death_tick=None)]).to_parquet(table)
            for fps, frames in ((16, 3), (32, 6), (64, 12)):
                renderer = CS2DemoRenderer({'video': {'fps': fps}})
                [clip] = renderer.get_player_clips(root / 'demo.dem', clips_path=table)
                self.assertEqual(clip.to_dict()['frames'], frames)
                self.assertEqual(clip.to_dict()['fps'], fps)
                self.assertEqual(CaptureWorker._clip_job(root / 'demo.dem', clip)['frames'], frames)


    def test_sequence_and_capture_timing_at_64_fps(self):
        job = dict(start_tick=600, end_tick=612, frames=12, fps=64, player_slot=1)
        sequence = cs2.build_csdm_sequence(job, 'clip.h264', 'audio')
        commands = {row['cmd']: row['tick'] for row in sequence['actions']}
        self.assertIn('host_framerate 64', commands)
        self.assertEqual(commands['cs2vulkan_capture_gate_off'], 613)
        log = '[600] Executing: startmovie audio wav\n[613] Executing: cs2vulkan_capture_gate_off\n'
        self.assertEqual(cs2.capture_timing(log, job)['frame0_tick'], 600)
        offset, _ = cs2.select_frames(list(range(20)), 12, fps=64)
        self.assertEqual(offset, 8)
        with self.assertRaises(ValueError):
            cs2.select_frames(list(range(21)), 12, fps=64)


    def test_64_fps_audio_uses_video_duration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'audio.wav'
            with wave.open(str(source), 'wb') as audio:
                audio.setparams((2, 2, 48000, 0, 'NONE', 'not compressed'))
                audio.writeframes(bytes(48000*4))
            with patch.dict(os.environ, FLAC_COMPRESSION='5'):
                metadata = cs2.encode_audio(source, root / 'audio.flac', 32, fps=64)
            with av.open(str(root / 'audio.flac')) as audio:
                self.assertEqual(sum(frame.samples for frame in audio.decode(audio=0)), 24000)
            self.assertEqual(metadata['samples'], 24000)

    def test_exact_start_for_both_tick_parities(self):
        with patch.dict(os.environ, CS2_DEMO_PLAYER_SLOT='69'):
            for start in (600, 601):
                with self.subTest(start=start):
                    job = dict(start_tick=start, end_tick=start + 12, frames=6, fps=32, player_slot=1)
                    sequence = cs2.build_csdm_sequence(job, 'clip.h264', 'audio')
                    commands = {row['cmd']: row['tick'] for row in sequence['actions']}
                    self.assertEqual(commands['host_framerate 32'], start - 1)
                    self.assertEqual(commands['startmovie audio wav'], start - 1)
                    # The stop command runs on the next frame after its scheduled tick.
                    end = commands['cs2vulkan_capture_gate_off'] + 1
                    log = f'[{start - 1}] Executing: startmovie audio wav\n[{end}] Executing: cs2vulkan_capture_gate_off\n'
                    self.assertEqual(cs2.capture_timing(log, job)['frame0_tick'], start)
