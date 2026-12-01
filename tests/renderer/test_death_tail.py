"""Render processed endpoints without adding another death tail."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from renderer.render import CS2DemoRenderer
from renderer.utils import get_capture_end_tick


class ProcessedClipTests(unittest.TestCase):
    def test_frame_alignment_stays_inside_processed_end(self):
        clip = dict(start_tick=600, end_tick=607)
        for fps, end in [(16, 604), (32, 606), (64, 607)]:
            with self.subTest(fps=fps):
                self.assertEqual(get_capture_end_tick(clip, fps), end)
        self.assertEqual(get_capture_end_tick(dict(clip, end_tick=620, death_tick=None), 32), 620)

    def test_render_table_keeps_processed_end_tick_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            table = root / "clips.parquet"
            row = dict(match_id="a" * 10, demo_sha256="a" * 64, map="de_dust2", team_side="T",
                       round_idx=0, pov_idx=0, player_slot=1, start_tick=600, end_tick=607,
                       death_tick=603, round_end_tick=620)
            pd.DataFrame([row]).to_parquet(table)
            renderer = CS2DemoRenderer({"video": {"fps": 32}})
            [clip] = renderer.get_player_clips(root / "demo.dem", clips_path=table)
            self.assertEqual(clip.end_tick, 606)
            metadata = dict(clip.to_dict(), frame0_tick=600, status="complete")
            renderer.generate_match_metadata(root / "demo.dem", root, clips_path=table, rendered_clips=[metadata])
            written = root / clip.clip_path.parent.parent / "render.parquet"
            result = pd.read_parquet(written).iloc[0]
            self.assertNotIn("end_tick", result.index)
            self.assertNotIn("round_end_tick", result.index)
            self.assertEqual(pd.read_parquet(table).iloc[0].end_tick, 607)
            self.assertEqual(result.requested_end_tick, 606)
            [resumed] = renderer.get_player_clips(root / "demo.dem", clips_path=table)
            self.assertEqual(resumed.end_tick, 606)
            self.assertEqual(json.loads((written.parent / "metadata.json").read_text())["expected_clips"], 1)
