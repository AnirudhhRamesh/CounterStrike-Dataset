"""Preprocessed clips drive capture, resume and match metadata without demo parsing."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from renderer.render import CS2DemoRenderer
from test_clips_table import make_clips_table


class RenderOnlyTests(unittest.TestCase):
    def test_capture_results_keep_selection_order_and_resume_notifications(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            demo, _ = make_clips_table(root / 'source')
            renderer = CS2DemoRenderer()
            clips = renderer.get_player_clips(demo, clips_path=root / 'source/clips.parquet')[:2]
            output = root / 'output'
            reported = []

            def capture(selected, paths, *, on_complete, on_status=None):
                completed = []
                for clip, path in zip(selected, paths):
                    metadata = dict(clip.to_dict(), frame0_tick=clip.start_tick, status='complete')
                    (path / 'metadata.json').write_text(json.dumps(metadata))
                    completed.append((path, metadata))
                on_complete(completed)
                return list(reversed(completed))

            manager = Mock(render_clips=Mock(side_effect=capture))
            with patch('renderer.render.ContainerManager', return_value=manager) as factory:
                result = renderer.render_clips(clips, output, on_complete=reported.extend)
                self.assertEqual([path for path, _ in result], [output / clip.clip_path for clip in clips])
                self.assertEqual(len(reported), 2)
                factory.assert_called_once_with(renderer.config)
                resumed = []
                self.assertEqual(renderer.render_clips(clips, output, on_complete=resumed.extend), result)
                self.assertEqual(resumed, result)
                self.assertEqual(manager.render_clips.call_count, 1)

    def test_match_metadata_preserves_preprocessing_and_tracks_partial_capture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            demo, _ = make_clips_table(root / 'source')
            source = root / 'source/clips.parquet'
            renderer = CS2DemoRenderer()
            clips = renderer.get_player_clips(demo, clips_path=source)
            match = root / clips[0].clip_path.parent.parent
            match.mkdir(parents=True)
            for name in ('actions', 'states', 'events'):
                (match / f'{name}.parquet').write_bytes(b'preprocessed labels')

            path = root / clips[0].clip_path
            path.mkdir(parents=True)
            (path / 'metadata.json').write_text(json.dumps(dict(clip_id=clips[0].key, frame0_tick=401, status='complete')))
            renderer.generate_match_metadata(demo, root, clips_path=source)
            table = pd.read_parquet(match / 'render.parquet')
            self.assertEqual(table.status.tolist(), ['complete'] + ['pending'] * 9)
            self.assertEqual(table.iloc[0].frame0_tick, 401)
            self.assertFalse(json.loads((match / 'metadata.json').read_text())['complete'])
            for name in ('actions', 'states', 'events'):
                self.assertEqual((match / f'{name}.parquet').read_bytes(), b'preprocessed labels')

            (path / 'metadata.json').unlink()
            renderer.generate_match_metadata(demo, root, clips_path=source)
            self.assertTrue(pd.read_parquet(match / 'render.parquet').status.eq('pending').all())

    def test_shared_match_keeps_clips_bytes_and_writes_render_settings(self):
        import shutil

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            demo, _ = make_clips_table(root / 'source')
            renderer = CS2DemoRenderer()
            clips = renderer.get_player_clips(demo, clips_path=root / 'source/clips.parquet')
            match = root / clips[0].clip_path.parent.parent
            match.mkdir(parents=True)
            source = match / 'clips.parquet'
            shutil.copyfile(root / 'source/clips.parquet', source)
            original = source.read_bytes()
            captures = [dict(clip.to_dict(), frame0_tick=clip.start_tick, status='complete') for clip in clips]
            paths = renderer.generate_match_metadata(demo, root, clips_path=source, rendered_clips=captures)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual({path.name for path in paths}, {'render.parquet', 'metadata.json'})
            settings = json.loads((match / 'metadata.json').read_text())
            self.assertEqual(settings['render_config'], renderer.config)
            self.assertEqual(settings['fov_lookup'], json.loads(Path('configs/renderer/fov_calculations.json').read_text()))
            self.assertTrue(settings['complete'])
