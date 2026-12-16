"""Cover the three failures observed in the 0.1K rendering run."""
import json
from types import SimpleNamespace

import pandas as pd
from dataset.annotations.masks import visibility


def test_eye_offsets_keep_preprocessing_ids_with_extra_awpy_players(monkeypatch):
    ids=[str(100+i) for i in range(10)]
    snapshots=pd.DataFrame({'tick':[64]*10,'steamid':ids,'team_num':[2]*5+[3]*5})
    offsets=pd.DataFrame({'tick':[64]*11,'steamid':['50']+ids,**{f'm_vecViewOffset.m_vec{a}':list(range(11)) for a in 'XYZ'}})
    parser=SimpleNamespace(parse_event=lambda _:pd.DataFrame({'tick':[64]}),parse_ticks=lambda *a,**kw:snapshots)
    monkeypatch.setattr(visibility,'DemoParser',lambda _:parser)
    monkeypatch.setattr(visibility,'Demo',lambda _:SimpleNamespace(ticks=lambda **kw:SimpleNamespace(to_pandas=lambda:offsets.copy())))
    result=visibility.read_eye_offsets('demo.dem')
    assert result.player_id.tolist()==list(range(10))
    assert result.eye_offset_z.tolist()==list(range(1,11))


def test_qa_failure_column_does_not_read_pandas_flags(tmp_path):
    from dataset.postprocessing.verification.clip_verifier import ClipVerifier
    run = ClipVerifier.__new__(ClipVerifier)
    run.config = {"fps": 32, "decoder": "cpu"}
    run.planned_clips = pd.DataFrame(dict(map=["de_dust2"], match_id=["a"]))
    run.checked_clips = pd.DataFrame([dict(match_id="a", round_id=1, pov_id=0, included=False, flags=["frozen_video"])])
    report = json.loads(run.write_reports(tmp_path)[0].read_text())
    assert report["rounds"][0]["flags"] == ["frozen_video"]
