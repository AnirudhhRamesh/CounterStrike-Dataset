"""Check that sequences keep repeated player POVs separate across rounds."""

import json
import os
import signal
import tempfile
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from renderer import cs2
from renderer.utils import CS2StartupError, get_clip_path


class CSDMSequenceTests(unittest.TestCase):
    def test_stop_cleans_up_children_after_the_launcher_exits(self):
        process = Mock(pid=123)
        process.poll.return_value = 0
        with patch.object(cs2.os, 'killpg', side_effect=[None, ProcessLookupError]) as kill_group:
            cs2.stop(process)
        self.assertEqual([call.args for call in kill_group.call_args_list], [(123, signal.SIGTERM), (123, 0)])
        process.wait.assert_called_once_with(timeout=5)

    def test_startup_failure_reports_a_hidden_dialog_timeout_or_vcon_error(self):
        cases = (
            ('', 120, 'within 120 seconds'),
            ('[Demo] Requesting playback of demo', 600, 'within 600 seconds'),
            ('VConComm failed to listen on port 29000', 1, 'VConComm failed to listen'),
        )
        for message, elapsed, expected in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                (directory / 'artifacts').mkdir()
                game = directory / 'install/game'
                job = dict(demo_path='demo.dem', sha256='a'*64, round_idx=14, pov_idx='2',
                           start_tick=600, end_tick=604, frames=2, fps=32, player_slot=3)
                process = Mock()
                process.poll.return_value = None

                def launch(_game, _cfg, output):
                    output.write_text(message)
                    return process

                with (patch.dict(os.environ, RENDER_JOB=str(directory), CS2_INSTALL=str(game.parent)),
                      patch.object(cs2, 'write_config', return_value=game / 'capture.cfg'),
                      patch.object(cs2, 'controller_log', return_value=game / 'csdm.log'),
                      patch.object(cs2, 'console_paths', return_value=[directory / 'artifacts/cs2.log']),
                      patch.object(cs2, 'install_controller'),
                      patch.object(cs2, 'playback_server', return_value=nullcontext(threading.Event())),
                      patch.object(cs2, 'launch', side_effect=launch),
                      patch.object(cs2, 'stop') as stop,
                      patch.object(cs2.time, 'monotonic', side_effect=(0, 0, 0, elapsed))):
                    with self.assertRaisesRegex(CS2StartupError, f'round 14, POV 2.*{expected}'):
                        cs2.render_clips([job])
                stop.assert_called_once_with(process)

    def test_launch_passes_the_configured_game_thread_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env = dict(STEAM_ROOT=str(root), CAPTURE_WIDTH="1280", CAPTURE_HEIGHT="720", CS2_THREADS="4",
                       RENDER_JOB=str(root), XDG_RUNTIME_DIR=str(root), XAUTHORITY=str(root / "Xauthority"))
            with (patch.dict(os.environ, env), patch.object(Path, 'exists', return_value=True),
                  patch.object(cs2.subprocess, 'Popen') as launch):
                cs2.launch(root, root / 'capture.cfg', root / 'cs2.log')
            args = launch.call_args.args[0]
            self.assertEqual(args[args.index('-threads') + 1], '4')

    def test_steam_uses_private_display_and_stops_on_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gameinfo = root / 'game/csgo/gameinfo.gi'
            gameinfo.parent.mkdir(parents=True)
            gameinfo.write_bytes(b'original')
            env = dict(RENDER_JOB=str(root), STEAM_ROOT=str(root), CS2_INSTALL=str(root))
            with (patch.dict(os.environ, env), patch.object(cs2.sys, 'argv', ['renderer.cs2', '--serve']),
                  patch.object(cs2.subprocess, 'Popen') as launch,
                  patch.object(cs2, 'stop') as stop,
                  patch.object(cs2.subprocess, 'run', return_value=Mock(returncode=0)) as probe,
                  patch.object(cs2.time, 'sleep', side_effect=RuntimeError('stop idle loop'))):
                with self.assertRaisesRegex(RuntimeError, 'stop idle loop'):
                    cs2.main()
            self.assertEqual(launch.call_args.args[0], [
                'xvfb-run', '--server-num=100', 'dbus-run-session', '--',
                str(root / 'steam.sh'), '-offline', '-cef-disable-gpu', '-silent',
            ])
            self.assertTrue(launch.call_args.kwargs['start_new_session'])
            self.assertEqual(launch.call_args.kwargs['stdout'].name, str(root / 'steam.log'))
            self.assertEqual(probe.call_args.kwargs['stdout'].name, str(root / 'steam-probes.log'))
            stop.assert_called_once_with(launch.return_value)
            self.assertEqual(gameinfo.read_bytes(), b'original')

    def test_same_pov_in_different_rounds_has_separate_media(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / 'worker'
            artifacts = directory / 'artifacts'
            artifacts.mkdir(parents=True)
            (directory / 'runtime').mkdir()
            game = root / 'install/game'
            log = game / 'csdm.log'
            jobs = [dict(demo_path=str(root / 'demo.dem'), sha256='a'*64, round_idx=round_idx, pov_idx='0',
                         start_tick=start, end_tick=start+4, frames=2, fps=32, player_slot=1)
                    for round_idx, start in ((1, 600), (4, 1200))]
            process = Mock()
            process.poll.return_value = None
            clock = {"now": 0.0}
            all_lines = []

            def launch(game, cfg, output):
                sequences = json.loads(next((game / 'csgo/demos').glob('*.dem.json')).read_text())
                self.assertEqual(len(sequences), len(jobs) + 1)
                self.assertEqual(sequences[0], {'actions': [{'tick': 96, 'cmd': 'go_to_next_sequence'}]})
                lines = all_lines
                for index, (job, sequence) in enumerate(zip(jobs, sequences[1:])):
                    commands = {action['cmd']: action['tick'] for action in sequence['actions']}
                    movie = next(command for command in commands if command.startswith('startmovie '))
                    arm = next(command for command in commands if command.startswith('cs2vulkan_arm_capture '))
                    raw = Path(arm.split(' ', 1)[1])
                    raw.write_bytes(f'video-{index}'.encode())
                    Path(str(raw)+'.frames').write_text('0\n1\n')
                    Path(str(raw)+'.json').write_text(json.dumps(dict(frames=2, gpu_capture_start_monotonic=1, gpu_capture_end_monotonic=2)))
                    Path(str(raw)+'.json.offsets').write_text('0\n')
                    wav = game / 'csgo/movie' / (movie.split()[1]+'.wav')
                    wav.parent.mkdir(parents=True, exist_ok=True)
                    wav.write_bytes(b'captured engine audio')
                    lines.extend([f'[{job["start_tick"]}] Executing: {movie}',
                                  f'[{job["end_tick"]+2}] Executing: cs2vulkan_capture_gate_off',
                                  f'[{job["end_tick"]+32}] Executing: endmovie',
                                  f'[{job["end_tick"]+32}] Executed: endmovie'])
                log.write_text('\n'.join(lines[:4])+'\n')
                return process

            def save_video(command, **kwargs):
                stop.assert_not_called()
                target = Path(command[-1])
                source = Path(command[command.index('-i')+1])
                target.write_bytes(source.read_bytes())

            def save_audio(wav, output, frames, **kwargs):
                # Each export exceeds the old batch deadline while still producing clips.
                clock["now"] += 75
                log.write_text('\n'.join(all_lines)+'\n')
                output.write_bytes(b'encoded lossless audio')
                return dict(sample_rate=48000, samples=3000, channels=2, bits_per_sample=16)

            with (patch.dict(os.environ, RENDER_JOB=str(directory), CS2_INSTALL=str(game.parent)),
                  patch.object(cs2, 'write_config', return_value=game / 'capture.cfg'),
                  patch.object(cs2, 'controller_log', return_value=log),
                  patch.object(cs2, 'console_paths', return_value=[]),
                  patch.object(cs2, 'install_controller'),
                  patch.object(cs2, 'playback_server', return_value=nullcontext(threading.Event())),
                  patch.object(cs2, 'launch', side_effect=launch) as start,
                  patch.object(cs2, 'stop') as stop,
                  patch.object(cs2, 'encode_audio', side_effect=save_audio),
                  patch.object(cs2, 'game_build', return_value={'patch_version': 'test'}),
                  patch.object(cs2.subprocess, 'run', side_effect=save_video),
                  patch.object(cs2.time, 'monotonic', side_effect=lambda: clock["now"]),
                  patch.object(cs2.time, 'sleep')):
                result = cs2.render_clips(jobs, timeout=60)
            self.assertEqual(start.call_count, 1)
            stop.assert_called_once_with(process)
            self.assertEqual([row['frame0_tick'] for row in result['clips']], [600, 1200])
            for index, round_idx in enumerate((0, 3)):
                output = artifacts / get_clip_path(round_idx, 0)
                self.assertEqual((output / 'rgb.mp4').read_bytes(), f'video-{index}'.encode())
                self.assertEqual((output / 'audio.flac').read_bytes(), b'encoded lossless audio')
                self.assertTrue((output / 'timing.json').exists())

    def test_repeated_round_and_pov_is_rejected(self):
        job = dict(demo_path='demo.dem', sha256='a'*64, round_idx=1, pov_idx='0')
        with self.assertRaisesRegex(ValueError, 'Duplicate round and player POV'):
            cs2.render_clips([job, job])
