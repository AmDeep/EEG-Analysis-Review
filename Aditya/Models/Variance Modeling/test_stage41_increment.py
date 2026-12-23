import numpy as np
import pandas as pd

import stage41_increment as inc
import stage42_coverage as coverage
import stage42_raw as raw


def example():
    return pd.DataFrame(dict(global_subject=["a","a","a","b","b","c"],
                             dataset=["A","A","A","A","A","B"],
                             amp=[1,-1,3,-4,1,-1], sd=[-2,-3,1,-1,-2,1],
                             rating=[1,0,1,-1,-2,1], pre=[1]*6, epoch=[1]*6))


def test_coverage_keeps_equal_numbers_per_person():
    d = example()
    r = coverage.individual(d).set_index("person")
    assert r.pairs.to_dict() == {"a": 2, "b": 1}
    assert r.loc["a","agreement"] == .75
    assert r.loc["a","strong_amp"] == 1
    assert r.loc["b","strong_sd"] == 1
    revised = coverage.individual(d.assign(rating=-d.rating)).set_index("person")
    np.testing.assert_array_equal(r.pairs, revised.pairs)


def test_raw_ties_and_disagreement():
    results = {r["subset"]:r for r in raw.analyze("example",example())}
    assert results["agree"]["gain"] == 0
    assert results["disagree"]["pairs"] == 3
    assert np.isclose(results["all"]["tie"], 1/9)


def test_paired_draws_and_reference_fit():
    a = example().rename(columns={"amp":"raw"})
    d = inc.prepare(a)
    assert len(set(inc.MODELS["all"])) == len(inc.MODELS["all"]) == 28
    args = (d, ["raw_scaled","raw_curve"], 20)
    fit = inc.refit(*args,np.random.default_rng(5))
    np.testing.assert_allclose(fit,inc.refit(*args,np.random.default_rng(5)))
    assert fit.shape == (21,2)
