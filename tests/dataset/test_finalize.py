"""Keep partial matches out of combined metadata and preserve completed match rows."""

import pandas as pd
import pytest

from dataset.release import finalize_dataset, save_match_metadata


def test_finalize_combines_ready_matches_and_ignores_partial_ones(tmp_path):
    for name in ['matches','rounds','clips']:
        folder = tmp_path / 'metadata'
        folder.mkdir(exist_ok=True)
        values = [dict(match_id='a', map='de_dust2', round_id=0, pov_id=0), dict(match_id='b', map='de_nuke', round_id=1, pov_id=1)]
        pd.DataFrame(values).to_parquet(folder/f'{name}.parquet', index=False)
    index = tmp_path / 'indexes/shards.parquet'
    save_match_metadata(tmp_path, 'de_dust2', 'a', index)
    b = save_match_metadata(tmp_path, 'de_nuke', 'b', index)
    (b/'complete.json').unlink()
    finalize_dataset(tmp_path / 'match-results', tmp_path)
    assert pd.read_parquet(tmp_path/'metadata/matches.parquet').match_id.tolist() == ['a']
    (b/'complete.json').write_text('{}')
    paths = finalize_dataset(tmp_path / 'match-results', tmp_path)
    assert len(paths) == 3
    assert pd.read_parquet(tmp_path/'metadata/clips.parquet').match_id.tolist() == ['a','b']


def test_finalize_rejects_duplicate_metadata_before_replacing_tables(tmp_path):
    for name in ['one','two']:
        folder = tmp_path/f'match-results/map=de_dust2/match={name}'
        folder.mkdir(parents=True)
        pd.DataFrame([dict(match_id='same')]).to_parquet(folder/'matches.parquet', index=False)
        (folder/'complete.json').write_text('{}')
    with pytest.raises(ValueError, match='Duplicate matches'):
        finalize_dataset(tmp_path / 'match-results', tmp_path)
    assert not (tmp_path/'metadata/matches.parquet').exists()
