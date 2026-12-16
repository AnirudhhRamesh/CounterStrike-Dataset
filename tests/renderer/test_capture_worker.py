"""Check capture setup and cleanup when external processes fail."""

import json
import subprocess
import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from shutil import copyfile
from threading import Event
from unittest.mock import Mock, patch

import yaml

from renderer.container import CaptureWorker
from renderer.render import Clip, DEFAULT_CONFIG
from renderer.utils import CS2StartupError


class CaptureWorkerTests(unittest.TestCase):
    def test_startup_failure_from_container_is_distinct_from_capture_failure(self):
        for startup_failure, error in ((True, CS2StartupError), (False, RuntimeError)):
            with self.subTest(startup_failure=startup_failure):
                (self.folder / 'error.json').write_text(json.dumps(dict(error='CS2 failed', startup_failure=startup_failure)))
                with self.assertRaises(error) as caught:
                    self.worker._check_container()
                self.assertIs(type(caught.exception), error)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.worker = CaptureWorker.__new__(CaptureWorker)
        self.worker.interrupted = Event()
        self.worker.folder = self.folder
        self.worker.container = 'cs2-capture-test'
        self.worker.steam = self.folder / 'shared-steam'
        self.worker.display_process = None
        self.worker.display_lock = self.folder / 'display-lock'
        self.worker.display_lock.mkdir()
        self.worker.mounted = True
        self.worker.closed = False
        self.worker.compose = ['docker', 'compose']

    def test_start_passes_capture_settings_and_only_required_compose_values(self):
        worker = self.worker
        worker._restore_shader_cache = Mock()
        worker._start_display = Mock(return_value={'DISPLAY': ':20', 'XAUTHORITY': str(self.folder / 'Xauthority')})
        worker.wait_for_file = Mock()
        config = yaml.safe_load(DEFAULT_CONFIG.read_text())
        config['video'].update(width=640, height=360, fps=64)

        with patch('renderer.container.subprocess.run') as run:
            worker.start(config)

        worker._start_display.assert_called_once_with(config['video'])
        worker._restore_shader_cache.assert_called_once_with(config)
        worker.wait_for_file.assert_called_once_with('ready', timeout=660)
        capture = dict(line.split('=', 1) for line in (self.folder / 'capture.env').read_text().splitlines())
        self.assertEqual([capture[name] for name in ('CAPTURE_WIDTH', 'CAPTURE_HEIGHT', 'CAPTURE_FPS')], ['640', '360', '64'])
        self.assertEqual(capture['DISPLAY'], ':20')
        self.assertEqual(capture['CS2_THREADS'], '4')
        self.assertEqual((capture['CAPTURE_POSES'], capture['CAPTURE_DEPTH']), ('1', '0'))
        self.assertEqual(capture['XAUTHORITY'], str(self.folder / 'Xauthority'))
        compose = dict(line.split('=', 1) for line in (self.folder / 'compose.env').read_text().splitlines())
        self.assertEqual(set(compose), {'CAPTURE_WORK', 'RENDER_HOME', 'STEAM_ROOT', 'CS2_GAME', 'CS2_XORG_SOCKET', 'CS2_HOSTNAME', 'CS2_UID', 'CS2_GID'})
        self.assertEqual(json.loads(compose['CS2_XORG_SOCKET']), '/tmp/.X11-unix/X20')
        self.assertEqual(json.loads(compose['STEAM_ROOT']), str(worker.steam))
        self.assertEqual(run.call_args_list[0].args[0][:7], ['sudo', '-n', 'mount', '-t', 'overlay', 'overlay', '-o'])
        self.assertIn('metacopy=on', run.call_args_list[0].args[0][7])
        self.assertEqual(run.call_args_list[-1].args[0][4:6], ['--progress', 'quiet'])
        self.assertEqual(run.call_args_list[-1].args[0][-5:], ['run', '--detach', '--name', worker.container, 'renderer'])

    def test_depth_without_poses_fails_before_starting_a_container(self):
        config = yaml.safe_load(DEFAULT_CONFIG.read_text())
        config.update(capture_depth=True, capture_poses=False)
        with patch('renderer.container.subprocess.run') as run:
            with self.assertRaisesRegex(ValueError, 'Enable capture_poses'):
                self.worker.start(config)
        run.assert_not_called()

    def test_32_fps_pose_capture_uses_the_installed_builds_demo_tick_reader(self):
        worker = self.worker
        worker._restore_shader_cache = Mock()
        worker._start_display = Mock(return_value={'DISPLAY': ':20', 'XAUTHORITY': str(self.folder / 'Xauthority')})
        worker.wait_for_file = Mock()
        config = yaml.safe_load(DEFAULT_CONFIG.read_text())
        game = worker.steam / 'steamapps/common/Counter-Strike Global Offensive/game/csgo'
        game.mkdir(parents=True)

        for version, slot in (('1.41.4.1', '67'), ('1.41.8.1', '69'), ('1.41.9.0', '69'), ('unknown', None)):
            with self.subTest(version=version), patch('renderer.container.subprocess.run'):
                (game / 'steam.inf').write_text(f'PatchVersion={version}\n')
                worker.start(config)
                capture = dict(line.split('=', 1) for line in (self.folder / 'capture.env').read_text().splitlines())
                self.assertEqual(capture.get('CS2_DEMO_PLAYER_SLOT'), slot)

    def test_depth_disables_msaa_in_game_settings_and_metadata(self):
        video_path = self.folder / 'steam/userdata/123/730/local/cfg/cs2_video.txt'
        video_path.parent.mkdir(parents=True)
        (self.folder / 'input').mkdir()
        (self.folder / 'artifacts').mkdir()
        demo = self.folder / 'demo.dem'
        demo.write_bytes(b'demo')

        for depth, msaa in ((True, '4'), (True, '0'), (False, '4')):
            with self.subTest(depth=depth, msaa=msaa):
                config = yaml.safe_load(DEFAULT_CONFIG.read_text())
                config.update(capture_depth=depth, capture_poses=True)
                settings = config['game']['video_settings']
                settings['setting.msaa_samples'] = msaa
                video_path.write_text('\n'.join(f'"{key}" "{value}"' for key, value in settings.items()) + '\n"setting.defaultres" "1280"\n"setting.defaultresheight" "720"\n')
                self.worker.config = config
                self.worker.demo = None

                _, configured = self.worker._prepare_capture(demo, config)

                expected = '0' if depth else msaa
                self.assertIn(f'"setting.msaa_samples" "{expected}"', video_path.read_text())
                self.assertEqual(configured['setting.msaa_samples'], expected)
                self.assertEqual(settings['setting.msaa_samples'], msaa)

    def test_interrupt_during_startup_stops_waiting(self):
        worker = self.worker
        worker._check_container = Mock(side_effect=worker.interrupted.set)
        with patch('renderer.container.time.sleep'):
            with self.assertRaisesRegex(CancelledError, 'Capture interrupted'):
                worker.wait_for_file('ready', timeout=660)
        worker._check_container.assert_called_once()

    def test_interrupt_during_clip_write_finishes_that_clip(self):
        worker = self.worker
        demo = self.folder / 'demo.dem'
        clip = Clip(demo, 'a'*10, 'de_dust2', 'T', 0, 0, 1, 600, 604)
        source = self.folder / 'artifacts/round=000/pov=00'
        source.mkdir(parents=True)
        (source / 'rgb.mp4').write_bytes(b'video')
        (source / 'audio.flac').write_bytes(b'audio')
        (source / 'depth.mkv').write_bytes(b'depth')
        (source / 'timing.json').write_text(json.dumps(dict(profiling={})))
        worker._prepare_capture = Mock(return_value=(demo, {}))
        worker._send_capture_request = Mock()
        output = self.folder / 'output'
        notifications = Mock()
        config = yaml.safe_load(DEFAULT_CONFIG.read_text())
        config.update(capture_poses=False, capture_depth=True)

        def copy_and_interrupt(source_path, output_path):
            copyfile(source_path, output_path)
            worker.interrupted.set()

        with patch('renderer.container.shutil.copyfile', side_effect=copy_and_interrupt):
            with self.assertRaisesRegex(CancelledError, 'Capture interrupted'):
                worker.render_clips(demo, [clip], [output], config, on_complete=notifications)

        self.assertEqual((output / 'rgb.mp4').read_bytes(), b'video')
        self.assertEqual((output / 'audio.flac').read_bytes(), b'audio')
        self.assertEqual((output / 'depth.mkv').read_bytes(), b'depth')
        self.assertEqual(json.loads((output / 'metadata.json').read_text())['status'], 'complete')
        notifications.assert_called_once()

    def test_reports_saved_clip_before_the_next_clip_is_ready(self):
        worker = self.worker
        worker._prepare_capture = Mock(return_value=(self.folder / 'demo.dem', {}))
        config = yaml.safe_load(DEFAULT_CONFIG.read_text())
        config.update(capture_poses=True, capture_depth=True)
        clips = [Clip(self.folder / 'demo.dem', 'a'*10, 'de_dust2', 'T', r, 0, 1, 600, 604) for r in (0, 1)]
        paths = [self.folder / 'output' / str(r) for r in (0, 1)]
        notifications = []

        def publish_clip(index):
            clip = clips[index]
            source = self.folder / 'artifacts' / f'round={clip.round_idx:03d}/pov=00'
            source.mkdir(parents=True)
            (source / 'rgb.mp4').write_bytes(b'video')
            (source / 'audio.flac').write_bytes(b'audio')
            for name in ('poses.parquet', 'cameras.parquet', 'depth.mkv'):
                (source / name).write_bytes(f'{index}:{name}'.encode())
            (source / 'timing.json').write_text(json.dumps(dict(frame0_tick=600, capture_end_tick=606, profiling={})))

        def publish_next_clip(_seconds):
            self.assertEqual(len(notifications), 1)
            self.assertTrue((paths[0] / 'metadata.json').exists())
            for name in ('poses.parquet', 'cameras.parquet', 'depth.mkv'):
                self.assertEqual((paths[0] / name).read_bytes(), f'0:{name}'.encode())
            self.assertFalse(paths[1].exists())
            self.assertFalse((self.folder / 'artifacts/round=000/pov=00').exists())
            publish_clip(1)
            (self.folder / 'result.json').write_text(json.dumps({'clips': [{}, {}]}))

        worker._send_capture_request = Mock(side_effect=lambda request: publish_clip(0))
        worker._check_container = Mock()
        with patch('renderer.container.time.sleep', side_effect=publish_next_clip):
            completed = worker.render_clips(clips[0].demo_path, clips, paths, config, on_complete=notifications.extend)
        self.assertEqual(completed, notifications)
        self.assertTrue(all('capture_elapsed_seconds' in row['profiling'] for _, row in completed))

    def test_display_failure_still_attempts_unmount_and_can_be_retried(self):
        worker = self.worker
        process = Mock(pid=123)
        process.poll.return_value = None
        process.wait.side_effect = RuntimeError('display wait failed')
        worker.display_process = process
        lock = worker.display_lock
        with patch('renderer.container.subprocess.run') as run:
            with self.assertRaisesRegex(RuntimeError, 'display wait failed'):
                worker.close()
            self.assertIn(['sudo', '-n', 'umount', str(self.folder / 'steam')], [call.args[0] for call in run.call_args_list])
            self.assertFalse(worker.mounted)
            self.assertFalse(worker.closed)
            self.assertTrue(lock.exists())
            self.assertNotIn(['sudo', '-n', 'rm', '-rf', '--', str(self.folder)], [call.args[0] for call in run.call_args_list])

            process.wait.side_effect = None
            worker.close()
            self.assertTrue(worker.closed)
            self.assertFalse(lock.exists())
            self.assertEqual(run.call_args.args[0], ['sudo', '-n', 'rm', '-rf', '--', str(self.folder)])
            count = run.call_count
            worker.close()
            self.assertEqual(run.call_count, count)

    def test_display_timeout_uses_kill_before_removing_files(self):
        process = Mock(pid=123)
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired('display', 20), 0]
        self.worker.display_process = process
        with patch('renderer.container.subprocess.run') as run:
            self.worker.close()
        commands = [call.args[0] for call in run.call_args_list]
        self.assertIn(['sudo', '-n', 'kill', '-KILL', '--', '-123'], commands)
        self.assertLess(commands.index(['sudo', '-n', 'kill', '-KILL', '--', '-123']), commands.index(['sudo', '-n', 'umount', str(self.folder / 'steam')]))
        self.assertTrue(self.worker.closed)
        self.assertIsNone(self.worker.display_process)

    def test_unmount_failure_preserves_the_mounted_files_for_retry(self):
        worker = self.worker
        def fail_unmount(command, **kwargs):
            if command[:3] == ['sudo', '-n', 'umount']:
                raise subprocess.CalledProcessError(1, command)

        with patch('renderer.container.subprocess.run', side_effect=fail_unmount) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                worker.close()
        self.assertTrue(worker.mounted)
        self.assertFalse(worker.closed)
        self.assertFalse(any(call.args[0][:4] == ['sudo', '-n', 'rm', '-rf'] for call in run.call_args_list))
        with patch('renderer.container.subprocess.run'):
            worker.close()
        self.assertFalse(worker.mounted)
        self.assertTrue(worker.closed)
