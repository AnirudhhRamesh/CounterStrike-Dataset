"""Plain clip rows drive rendering and remain readable after capture."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from renderer.render import CS2DemoRenderer
from renderer.utils import sha256


def make_clips_table(folder, rounds=1):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    demo = folder / "demo.dem"
    demo.write_bytes(b"test demo; loading clips must never instantiate DemoParser")
    digest = sha256(demo)
    identity = dict(match_id=digest[:10], demo_sha256=digest, map="de_dust2")
    rows = [dict(identity, round_idx=r, pov_idx=p, player_slot=p + 1,
                 team_side="T" if p < 5 else "CT", start_tick=400 + r * 100,
                 end_tick=404 + r * 100, round_end_tick=404 + r * 100, death_tick=None)
            for r in range(rounds) for p in range(10)]
    # No custom schema metadata is needed to load a clips table.
    table = pa.Table.from_pylist(rows).replace_schema_metadata(None)
    pq.write_table(table, folder / "clips.parquet")
    return demo, dict(identity, total_clips=len(rows))


class ClipsTableTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.demo, self.job = make_clips_table(self.path)
        match_path = patch("renderer.render.get_match_path", return_value=Path(f"map={self.job['map']}/match={self.job['match_id']}"))
        match_path.start()
        self.addCleanup(match_path.stop)

    def load(self):
        return CS2DemoRenderer().get_player_clips(demo_path=self.demo, clips_path=self.path / "clips.parquet")

    def test_rendering_writes_separate_table_without_changing_preprocessing(self):
        source = pq.read_table(self.path / "clips.parquet")
        source = source.append_column("preprocessing_note", pa.array(["reviewed"] * len(source)))
        source = source.append_column("steamid", pa.array(["private-id"] * len(source)))
        source = source.append_column("player_name", pa.array(["private-name"] * len(source)))
        pq.write_table(source, self.path / "clips.parquet")
        original = (self.path / "clips.parquet").read_bytes()
        renderer = CS2DemoRenderer()
        plan = renderer.get_player_clips(demo_path=self.demo, clips_path=self.path / "clips.parquet")
        match_path = self.path / plan[0].clip_path.parent.parent
        match_path.mkdir(parents=True)
        labels = ("actions.parquet", "states.parquet", "events.parquet")
        for name in labels:
            (match_path / name).write_bytes(b"existing labels")
        rows = [dict(clip_id=clip.key, match_id=clip.match_id, render_config=renderer.config,
                     frame0_tick=clip.start_tick + 1, status="complete") for clip in plan]
        with patch.dict("sys.modules", demoparser2=None):
            paths = renderer.generate_match_metadata(self.demo, self.path, rendered_clips=rows, clips_path=self.path / "clips.parquet")
        self.assertEqual({path.name for path in paths}, {"metadata.json", "render.parquet"})
        for name in labels:
            self.assertEqual((match_path / name).read_bytes(), b"existing labels")
        table = pq.read_table(match_path / "render.parquet", partitioning=None)
        output = table.to_pandas()
        self.assertEqual(output.frame0_tick.tolist(), [401] * 10)
        self.assertTrue(output.status.eq("complete").all())
        self.assertEqual(output.requested_start_tick.tolist(), [400] * 10)
        self.assertEqual(output.requested_end_tick.tolist(), [404] * 10)
        self.assertNotIn("preprocessing_note", output)
        self.assertEqual((self.path / "clips.parquet").read_bytes(), original)
        self.assertFalse((match_path / "clips.parquet").exists())
        self.assertNotIn("steamid", output)
        self.assertNotIn("player_name", output)
        self.assertEqual(set(table.schema.metadata), {b"pandas"})
        self.assertEqual([clip.key for clip in self.load()], [clip.key for clip in plan])

    def test_plain_clips_table_loads_without_parsing_demo(self):
        with (patch.dict("sys.modules", demoparser2=None),
              patch("renderer.utils.sha256", side_effect=AssertionError("Demo was hashed again"))):
            clips = self.load()
        self.assertEqual(len(clips), 10)
        self.assertTrue(all(clip.demo_path == self.demo.resolve() for clip in clips))
