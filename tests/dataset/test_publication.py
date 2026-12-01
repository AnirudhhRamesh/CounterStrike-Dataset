"""Check uploads and combined statistics separately from the local pipeline."""


import pytest



def test_saved_normalization_uses_counts_and_within_match_variance():
    import numpy as np
    from dataset.postprocessing.normalization import merge_normalization_stats

    values = [np.array([0., 2.]), np.array([8., 8., 9., 11.])]
    reports = [dict(fps=32, frames=len(array), clips=1, stats={"state.pos_x": dict(count=len(array), mean=float(array.mean()),
                    std=float(array.std()), min=float(array.min()), max=float(array.max()))}) for array in values]
    result = merge_normalization_stats(reports)
    all_values = np.concatenate(values)
    assert result["frames"] == len(all_values)
    assert result["stats"]["state.pos_x"]["mean"] == pytest.approx(all_values.mean())
    assert result["stats"]["state.pos_x"]["std"] == pytest.approx(all_values.std())
