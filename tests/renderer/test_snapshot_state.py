"""Reject missing demo state before saving a clip and preserve recording boundaries."""
import json
import os
import tempfile
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from renderer import cs2


class SnapshotStateTests(unittest.TestCase):
    def test_missing_snapshot_rejects_media_and_stops_the_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / 'worker'
            (directory / 'artifacts').mkdir(parents=True)
            game = root / 'install/game'
            log = game / 'csdm.log'
            console = game / 'console.log'
            jobs = [dict(demo_path=str(root / 'demo.dem'), sha256='a' * 64, round_idx=round_idx, pov_idx='2', start_tick=start, end_tick=start + 128, frames=64, fps=32, player_slot=4) for round_idx, start in ((1, 1362), (2, 6287))]
            process = Mock()
            process.poll.return_value = None
            observed = []

            def launch(game, cfg, output):
                observed.extend(json.loads(next((game / 'csgo/demos').glob('*.dem.json')).read_text()))
                console.write_text('Cannot process snapshot tick 35738, it is a delta from tick 35737, which we do not have\n')
                log.write_text('[1522] Executed: endmovie\n')
                return process

            with (patch.dict(os.environ, RENDER_JOB=str(directory), CS2_INSTALL=str(game.parent)),
                  patch.object(cs2, 'write_config', return_value=game / 'capture.cfg'),
                  patch.object(cs2, 'controller_log', return_value=log),
                  patch.object(cs2, 'console_paths', return_value=[console]),
                  patch.object(cs2, 'install_controller'),
                  patch.object(cs2, 'playback_server', return_value=nullcontext(threading.Event())),
                  patch.object(cs2, 'launch', side_effect=launch),
                  patch.object(cs2, 'stop') as stop,
                  patch.object(cs2, '_save_clip_media') as save):
                with self.assertRaisesRegex(RuntimeError, 'lost demo snapshot state'):
                    cs2.render_clips(jobs, timeout=1)

            stop.assert_called_once_with(process)
            save.assert_not_called()
            self.assertEqual(observed[0], {'actions': [{'tick': 96, 'cmd': 'go_to_next_sequence'}]})
            self.assertEqual(len(observed), len(jobs) + 1)
            for index, job in enumerate(jobs):
                commands = {action['cmd']: action['tick'] for action in observed[index + 1]['actions']}
                self.assertEqual(next(tick for command, tick in commands.items() if command.startswith('startmovie ')), job['start_tick'])
                self.assertEqual(commands['cs2vulkan_capture_gate_off'], job['end_tick'] + 2)
                self.assertEqual(commands['endmovie'], job['end_tick'] + 32)


if __name__ == '__main__':
    unittest.main()
