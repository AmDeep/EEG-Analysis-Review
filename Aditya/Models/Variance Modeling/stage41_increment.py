"""Test incremental EEG value for matched within-person laser changes."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import stage37_change as base
from stage40_refit import counts_by_study

OUT = Path("stage41_increment")
DRAWS = 3000
AMP = ["raw_scaled", "raw_curve", "n2p2_amplitude_z", "n2p2_amplitude_pz"]
SD = [f for f in base.FEATURES if f.startswith("response_variability_")]
BANDS = [f for f in base.FEATURES if f.startswith(("sensorimotor_", "theta_cz_", "midline_theta_"))]
OTHERS = [f for f in base.FEATURES if f not in AMP + SD + BANDS]
MODELS = {
    "amplitude": AMP,
    "plus_voltage_sd": AMP + SD,
    "plus_bands": AMP + BANDS,
    "plus_other": AMP + OTHERS,
    "all": AMP + SD + BANDS + OTHERS,
    "without_voltage_sd": AMP + BANDS + OTHERS,
    "without_amplitude": SD + BANDS + OTHERS,
}


def prepare(d):
    # A flexible amplitude-only comparator includes the same normalized inputs.
    x = d.assign(raw_scaled=d.raw / 5, raw_curve=np.tanh(d.raw / 5))
    return x.reset_index(drop=True)


def refit(a, cols, draws, rng):
    x = a[cols].clip(-8, 8).values
    y = a.rating.values
    groups = a.groupby(base.ID, sort=False)
    ids = list(groups.indices.values())
    site = groups.dataset.first()
    mult = counts_by_study(site, rng, draws)
    # Equal weight per training study, then per patient, then per pair.
    w = mult / site.map(site.value_counts()).values
    w *= ((mult @ np.array([len(ix) for ix in ids])) / site.nunique())[:, None]
    n = len(cols)
    gram = np.array([x[ix].T @ x[ix] / len(ix) for ix in ids])
    cross = np.array([x[ix].T @ y[ix] / len(ix) for ix in ids])
    xx = (w @ gram.reshape(len(ids), -1)).reshape(-1, n, n)
    beta = np.linalg.solve(xx + 500*np.eye(n), (w @ cross)[..., None])[..., 0]
    np.testing.assert_allclose(beta[0], base.train(a, cols), atol=1e-8)
    return beta


def calculate(a, b, transfer, seed):
    assert set(a[base.ID]).isdisjoint(b[base.ID])
    a, b = prepare(a), prepare(b)
    person, ids = pd.factorize(b[base.ID])
    family = b.groupby(base.ID).dataset.first().loc[ids]
    freq = counts_by_study(family, np.random.default_rng(seed + 1), DRAWS)
    y = b.rating.values
    by_site, rows, benchmark = [], [], {}
    subsets = {"all": np.ones(len(y), bool), "small_amplitude": abs(b.raw.values) <= 5,
               "adjacent": b.epoch.values == 1}
    for model, cols in MODELS.items():
        # Identical draws across models give paired comparisons.
        beta = refit(a, cols, DRAWS, np.random.default_rng(seed))
        x = b[cols].clip(-8, 8).values
        pred = x @ beta[0]
        for study, g in b.groupby("dataset"):
            ix = g.index
            acc = (1 + np.sign(pred[ix])*np.sign(y[ix])) / 2
            by_site.append(dict(transfer=transfer, study=study, model=model, people=g[base.ID].nunique(),
                                pairs=len(ix), direction=pd.Series(acc,index=ix).groupby(g[base.ID]).mean().mean(),
                                mae=pd.Series(abs(pred[ix]-y[ix]),index=ix).groupby(g[base.ID]).mean().mean()))
        for name, mask in subsets.items():
            if name != "all" and model not in ("all", "amplitude"):
                continue
            ix = person[mask]
            counts = np.bincount(ix, minlength=len(ids))
            weights = freq / (freq[:, counts > 0].sum(axis=1)[:, None] * counts.clip(min=1))
            metrics = {"direction": [], "mae": []}
            for start in range(0, DRAWS + 1, 64):
                sl = slice(start, start + 64)
                delta = beta[sl] @ x[mask].T
                wt = weights[sl][:, ix]
                score = (1 + np.sign(delta) * np.sign(y[mask])) / 2
                metrics["direction"].extend((wt*score).sum(1))
                metrics["mae"].extend((wt*abs(delta-y[mask])).sum(1))
            for metric, values in metrics.items():
                v = np.asarray(values)
                if model == "amplitude":
                    benchmark[name, metric] = v
                gain = (v - benchmark[name, metric]) * (1 if metric == "direction" else -1)
                lo, hi = np.percentile(gain[1:], [2.5, 97.5])
                rows.append(dict(transfer=transfer, subset=name, model=model, metric=metric,
                                 people=(counts>0).sum(), pairs=mask.sum(), estimate=v[0],
                                 gain=gain[0], low=lo, high=hi))
    return rows, by_site


def main():
    OUT.mkdir(exist_ok=True)
    source = pd.concat([base.make(base.training_data(n).assign(dataset=n))
                        for n in ("Munich", "Nickel", "Tiemann")], ignore_index=True)
    target = base.make(base.zhao())
    assert (len(source), len(target)) == (16235, 12283)
    rows, sites = [], []
    for a, b, label, seed in [(source,target,"to_Zhao",41),(target,source,"from_Zhao",43)]:
        summary, study = calculate(a,b,label,seed)
        rows.extend(summary)
        sites.extend(study)
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"results.csv",index=False)
    table = pd.DataFrame(sites)
    table.to_csv(OUT/"by_study.csv",index=False)
    print(results.query("metric=='direction' or model=='all'").round(5).to_string(index=False))
    sites = table.pivot(index="study",columns="model",values="direction")
    print((sites["all"]-sites.amplitude).round(4))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
