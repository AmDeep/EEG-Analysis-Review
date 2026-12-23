import numpy as np
import pandas as pd

import stage43_waveform as wave


def test_history_excludes_both_events_and_other_people():
    x = np.arange(12.0)[:, None]
    people = np.repeat(["a","b"],6)
    ix = np.array([4,10])
    expected = np.array([[1.5],[7.5]])
    np.testing.assert_allclose(wave.prior_template(x,people,ix),expected)
    x[[4,5,10,11]] = 10000
    np.testing.assert_allclose(wave.prior_template(x,people,ix),expected)


def test_waveform_swap_and_future_invariance():
    x = np.random.default_rng(43).normal(size=(10,250))
    people = np.repeat("a",len(x))
    def features(v):
        return wave.waveform_features(v,people,np.array([5]),np.array([7]))
    before = features(x)
    x[6] = 100
    x[8:] = -200
    pd.testing.assert_frame_equal(features(x),before)
    x[[5,7]] = x[[7,5]]
    np.testing.assert_allclose(features(x),-before,atol=1e-10)


def test_personal_peaks_and_fixed_windows():
    x = np.zeros((6,250))
    x[:,41:49] = -2
    x[:,105:113] = 3
    x[:,45] -= 1
    x[:,109] += 1
    x[-1,41:49] -= 5
    x[-1,105:113] += 10
    row = wave.waveform_features(x,np.repeat("a",6),np.array([4]),np.array([5])).iloc[0]
    assert row.personal_n == 1 and row.personal_p == 2
    assert row.fixed_n == row.fixed_p == row.n_time == row.p_time == 0
    assert np.isfinite(row).all()
