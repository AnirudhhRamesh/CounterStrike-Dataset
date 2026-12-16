"""Keep detailed QA failures available when later processing fails."""

import json

import pandas as pd
import pytest

from dataset.postprocessing import postprocessor
from dataset.utils import write_json
from dataset.postprocessing.verification.clip_verifier import ClipVerifier


def verifier():
    result = ClipVerifier.__new__(ClipVerifier)
    result.config = {"fps": 32, "decoder": "cpu"}
    result.matches = pd.DataFrame({"match_id": ["abc"]})
    result.planned_clips = pd.DataFrame({"map": ["de_nuke"] * 3, "match_id": ["abc"] * 3})
    result.checked_clips = pd.DataFrame([
        {"match_id": "abc", "round_id": 3, "pov_id": 0, "included": True, "flags": [], "label_error": None},
        {"match_id": "abc", "round_id": 3, "pov_id": 5, "included": False, "flags": ["label_integrity"], "label_error": "Missing state ticks"},
        {"match_id": "abc", "round_id": 4, "pov_id": 0, "included": True, "flags": [], "label_error": None},
    ])
    return result


def test_report_keeps_clip_errors_and_rejects_the_whole_round(tmp_path):
    paths = verifier().write_reports(tmp_path)
    assert paths == [tmp_path / "clips/map=de_nuke/match=abc/verification.json"]
    report = json.loads(paths[0].read_text())
    assert report["rounds"] == [
        {"round_idx": 3, "included": False, "flags": ["label_integrity"]},
        {"round_idx": 4, "included": True, "flags": []},
    ]
    assert report["clips"][0]["included"] is True
    assert report["clips"][1]["label_error"] == "Missing state ticks"
    assert report["clips"][2]["label_error"] is None
    first = paths[0].read_bytes()
    verifier().write_reports(tmp_path)
    assert paths[0].read_bytes() == first
    assert not list(tmp_path.rglob("*.tmp"))


def test_pipeline_saves_report_before_later_metadata_failure(monkeypatch, tmp_path):
    checked = verifier()
    checked.verify = lambda *args, **kwargs: None
    def fail(*args, **kwargs):
        raise OSError("metadata write failed")
    checked.write_manifests = fail
    monkeypatch.setattr(postprocessor, "ClipVerifier", lambda _: checked)
    run = postprocessor.DatasetPostprocessor(tmp_path, {"verification_config": "unused"})
    match = run.dataset / "clips/map=de_nuke/match=abc"
    write_json(match / "capture.json", dict(row=dict(match_id="abc"), render_config={}))
    with pytest.raises(OSError, match="metadata write failed"):
        run.process_match(match)
    report = json.loads((match / "verification.json").read_text())
    assert report["clips"][1]["label_error"] == "Missing state ticks"


def test_movement_review_lists_the_clip_and_preserves_round_inclusion(tmp_path):
    checked = verifier()
    checked.checked_clips["sample_key"] = ["r03_p00", "r03_p05", "r04_p00"]
    checked.checked_clips["movement_without_input_intervals"] = [None, [], [[3, 343]]]
    report = json.loads(checked.write_reports(tmp_path)[0].read_text())
    assert report["movement_review_clips"] == ["r04_p00"]
    assert report["clips"][2]["movement_without_input_intervals"] == [[3, 343]]
    assert report["rounds"][1] == dict(round_idx=4, included=True, flags=[])
