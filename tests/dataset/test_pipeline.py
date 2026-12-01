"""Check local stage execution and its shared per-match interface."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

import pipeline as module
from pipeline import DatasetPipeline
from dataset.utils import active_capture_seconds, discover_demos
from dataset.preprocessing.checks import split_demo_mask
from dataset.preprocessing import preprocessor
from dataset.preprocessing.preprocessor import DatasetPreprocessor
from dataset.utils import sha256


@pytest.fixture
def local_pipeline(tmp_path, monkeypatch):
    demos = tmp_path / "demos"
    demos.mkdir()
    for name in ("one.dem", "two.dem"):
        (demos / name).write_bytes(name.encode())
    config = yaml.safe_load(Path(module.DEFAULT_CONFIG).read_text())
    render_config = tmp_path / "render.yaml"
    render_config.write_text("{}\n")
    config["render_config"] = str(render_config)
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(yaml.safe_dump(config))
    calls = []

    class Processor:
        def __init__(self, output, config):
            self.output = output

        def process(self, demo, *, on_status=None):
            if on_status is not None:
                on_status("Reading replay")
            calls.append("preprocess")
            digest = sha256(demo)
            return dict(match_id=digest[:10], demo_sha256=digest, demo_path=str(demo), map="de_dust2", total_clips=1,
                        planned_clips=1, excluded_clips=0, prepared_path=str(tmp_path), duration_seconds=1., tick_rate=64, flags=[])

        write_manifest = DatasetPreprocessor.write_manifest

    class Renderer:
        def __init__(self, config):
            self.config = {}

        def get_player_clips(self, *args):
            return []

        def render_clips(self, clips, output, on_complete=None, on_status=None):
            calls.append("render")
            return []

        def generate_match_metadata(self, *args, **kwargs):
            pass

    monkeypatch.setattr(module, "DatasetPreprocessor", Processor)
    monkeypatch.setattr(module, "CS2DemoRenderer", Renderer)
    return DatasetPipeline(tmp_path / "run", config_path), demos, calls


def test_discovers_only_demos_including_subfolders(tmp_path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "a.dem").write_bytes(b"a")
    (tmp_path / "nested/b.dem").write_bytes(b"b")
    (tmp_path / "notes.txt").write_text("notes")
    assert discover_demos(tmp_path) == [tmp_path / "a.dem", tmp_path / "nested/b.dem"]
    assert discover_demos(tmp_path / "nested/b.dem") == [tmp_path / "nested/b.dem"]


def test_split_demo_check_covers_numbered_parts_and_siblings():
    rows = pd.DataFrame([
        (1, "de_ancient", "falcons-vs-astralis-m1-ancient-p1.dem"),
        (2, "de_dust2", "match-PT-2.dem.zst"),
        (2, "de_dust2", "match.dem"),
        (2, "de_nuke", "match-m2-nuke.dem"),
        (3, "de_dust2", "other-match.dem"),
    ], columns=["hltv_match_id", "map", "archive_member"])
    assert split_demo_mask(rows).tolist() == [True, True, True, False, False]


def test_workshop_addon_is_excluded_before_reading_events(tmp_path, monkeypatch):
    class HeaderOnlyParser:
        def __init__(self, path):
            pass

        def parse_header(self):
            return {"map_name": "de_dust2", "patch_version": "14190", "addons": "1234567890"}

    monkeypatch.setattr(preprocessor, "DemoParser", HeaderOnlyParser)
    demo = tmp_path / "workshop.dem"
    demo.write_bytes(b"demo")
    pipeline = DatasetPipeline(tmp_path / "run")

    result = pipeline.preprocess_demo(demo)
    assert result["flags"] == ["workshop_addon"]
    assert result["workshop_addons"] == "1234567890"
    assert result["total_clips"] == 0
    assert pd.read_parquet(pipeline.work / "manifest.parquet").empty
    assert pipeline.run(stage="render")["matches"][0]["excluded"]


def test_preprocess_generates_manifest_and_does_not_render(local_pipeline):
    pipeline, demos, calls = local_pipeline
    summary = pipeline.run(demos, stage="preprocess")
    manifest = pd.read_parquet(pipeline.work / "manifest.parquet")
    assert len(manifest) == 2 and "split" not in manifest
    assert calls == ["preprocess", "preprocess"]
    assert len(summary["matches"]) == 2
    assert pipeline.work.name == "work"
    assert pipeline.dataset == pipeline.work.parent / "dataset"


def test_render_uses_preprocessing_outputs_without_reparsing(local_pipeline):
    pipeline, demos, calls = local_pipeline
    pipeline.run(demos, stage="preprocess")
    pipeline.run(stage="render")
    assert calls == ["preprocess", "preprocess", "render", "render"]
    assert len(list((pipeline.work / "dataset" / "clips").glob("map=*/match=*/capture.json"))) == 2


def test_render_resume_does_not_start_renderer(local_pipeline, monkeypatch):
    pipeline, demos, calls = local_pipeline
    pipeline.run(demos, stage="preprocess")
    pipeline.run(stage="render")
    monkeypatch.setattr(module, "CS2DemoRenderer", lambda *args: pytest.fail("Already captured"))
    pipeline.run(stage="render")
    assert calls.count("render") == 2


def test_local_render_shows_clip_progress(local_pipeline, monkeypatch, capsys):
    pipeline, demos, _ = local_pipeline
    pipeline.run(demos / "one.dem", stage="preprocess")
    capsys.readouterr()

    def render_match(demo_path, match_path, on_complete, *, on_status):
        assert "preparing render" in capsys.readouterr().err
        on_status("launching containers (0/5 ready)")
        assert "launching containers (0/5 ready)" in capsys.readouterr().err
        on_status("waiting for first clip")
        assert "waiting for first clip" in capsys.readouterr().err
        on_complete([(match_path, {})])
        return {}

    monkeypatch.setattr(pipeline, "render_match", render_match)
    pipeline.run(stage="render")
    assert "Rendering: 100%" in capsys.readouterr().err


def test_all_renders_every_match_before_postprocessing(local_pipeline, monkeypatch, capsys):
    pipeline, demos, calls = local_pipeline
    monkeypatch.setattr(module.sys.stderr, "isatty", lambda: True)

    def finish(match, *, on_status):
        assert calls.count("render") == 2
        calls.append("postprocess")
        on_status("1/1 clips checked · Round 1")
        return dict(verified_pov_hours=1.)

    def annotate(match, *, on_status):
        calls.append("annotate")
        on_status("Masks 1/1 clips")
        return {}

    def pack(match, output, *, on_status):
        assert output == pipeline.dataset
        calls.append("pack")
        on_status("1/1 clips packed · Shard 1/1")
        return dict(verified_pov_hours=1.)

    monkeypatch.setattr(pipeline, "postprocess_match", finish)
    monkeypatch.setattr(pipeline, "annotate_match", annotate)
    monkeypatch.setattr(pipeline, "pack_match", pack)
    summary = pipeline.run(demos)
    assert calls == ["preprocess", "preprocess", "render", "render", "postprocess", "postprocess", "annotate", "annotate", "pack", "pack"]
    assert summary["verified_pov_hours"] == 2
    output = capsys.readouterr().err
    assert "Preprocessing 1/2: Reading replay" in output
    assert "Verifying media 2/2: 1/1 clips checked" in output
    assert "Generating annotations 2/2: Masks 1/1 clips" in output
    assert "Packing shards 2/2: 1/1 clips packed" in output


def test_postprocess_does_not_require_demos_or_launch_rendering(local_pipeline, monkeypatch):
    pipeline, demos, calls = local_pipeline
    pipeline.run(demos, stage="preprocess")
    pipeline.run(stage="render")
    monkeypatch.setattr(module, "DatasetPreprocessor", lambda *args: pytest.fail("Must not preprocess"))
    monkeypatch.setattr(module, "CS2DemoRenderer", lambda *args: pytest.fail("Must not render"))
    monkeypatch.setattr(pipeline, "postprocess_match", lambda *args, **kwargs: dict(verified_pov_hours=1.))
    assert pipeline.run(stage="postprocess")["verified_pov_hours"] == 2


def test_excluded_demos_do_not_render_or_require_postprocessing(local_pipeline, monkeypatch):
    pipeline, demos, calls = local_pipeline
    original = module.DatasetPreprocessor.process
    def excluded(self, demo, *, on_status=None):
        return dict(original(self, demo, on_status=on_status), total_clips=0)
    monkeypatch.setattr(module.DatasetPreprocessor, "process", excluded)
    summary = pipeline.run(demos)
    assert calls == ["preprocess", "preprocess"]
    assert pd.read_parquet(pipeline.work / "manifest.parquet").empty
    assert summary["matches"] == []


def test_added_demos_extend_preprocessing_outputs(local_pipeline):
    pipeline, demos, calls = local_pipeline
    pipeline.run(demos, stage="preprocess")
    (demos / "new.dem").write_bytes(b"new")
    pipeline.run(demos, stage="preprocess")
    assert len(pd.read_parquet(pipeline.work / "manifest.parquet")) == 3


def test_overlap_timing():
    assert active_capture_seconds([(1, 4), (2, 5), (9, 11)]) == 6


def test_annotate_only_does_not_repeat_preprocessing_rendering_or_qa(local_pipeline, monkeypatch):
    pipeline, demos, calls = local_pipeline
    pipeline.run(demos, stage="preprocess")
    pipeline.run(stage="render")
    before = calls.copy()
    monkeypatch.setattr(pipeline, "preprocess_demo", lambda *a: pytest.fail("Must not preprocess"))
    monkeypatch.setattr(pipeline, "render_match", lambda *a: pytest.fail("Must not render"))
    monkeypatch.setattr(pipeline, "postprocess_match", lambda *a: pytest.fail("Must not run QA"))
    monkeypatch.setattr(pipeline, "pack_match", lambda *a: pytest.fail("Must not pack"))
    annotated = []
    monkeypatch.setattr(pipeline, "annotate_match", lambda match, **kwargs: annotated.append(match) or {})
    pipeline.run(stage="annotate")
    assert len(annotated) == 2
    assert calls == before
