import numpy as np
import pandas as pd

import stage40_refit as refit
from stage37_selection import compare_changes


def test_resampling_preserves_study_sizes():
    labels = np.array(["a", "a", "b", "c", "c", "c"])
    counts = refit.counts_by_study(labels, np.random.default_rng(9), 25)
    assert np.all(counts[0] == 1)
    assert np.any(counts[1:] > 1)
    for name in np.unique(labels):
        keep = labels == name
        assert np.all(counts[:, keep].sum(axis=1) == keep.sum())


def test_score_reverses_and_can_abstain():
    earlier = np.zeros((3, len(refit.laser.FEATURES)))
    later = earlier.copy()
    later[:, 0] = [-3, 0.25, 2]
    weights = pd.Series(1.0, index=refit.laser.FEATURES)
    np.testing.assert_array_equal(compare_changes(earlier, later, weights, 1), [-1, 0, 1])
    np.testing.assert_array_equal(compare_changes(later, earlier, weights, 1), [1, 0, -1])


def test_timing_excludes_gaps():
    t = np.array([10, 15, 20, 25, 50, 55, 60, 65])
    x = (t >= 50).astype(float)
    frame = pd.DataFrame(dict(participant="x", visit="test", seconds=5, start_s=t,
                              artifact_uv=40, sensorimotor_alpha=x, sensorimotor_beta=1-x))
    row = refit.rest.summarize(frame, 5).iloc[0]
    assert row.alpha_rough == row.beta_rough == 0
    assert np.isclose(row.coupling, -1)
