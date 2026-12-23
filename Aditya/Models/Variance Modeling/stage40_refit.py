"""Participant bootstrap with model refitting for the two main transfer questions."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import stage37_change as laser
import stage39_temporal as rest

OUT = Path("stage40_refit")
DRAWS = 3000


def counts_by_study(labels, rng, draws):
    """Row 0 reproduces the original sample. Each other row preserves study sizes."""
    labels = np.asarray(labels)
    counts = np.ones((draws + 1, len(labels)), dtype=int)
    for label in np.unique(labels):
        ix = np.flatnonzero(labels == label)
        counts[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=draws)
    return counts


def report(task, estimates):
    rows = []
    for name, values in estimates.items():
        values = np.asarray(values)
        assert values.shape == (DRAWS + 1,) and np.isfinite(values).all()
        lo, hi = np.percentile(values[1:], [2.5, 97.5])
        rows.append(dict(task=task, metric=name, estimate=values[0], low=lo, high=hi))
    return rows


def laser_refits(rng):
    a = pd.concat([laser.make(laser.training_data(n).assign(dataset=n))
                   for n in ["Munich", "Nickel", "Tiemann"]], ignore_index=True)
    b = laser.make(laser.zhao())
    assert set(a[laser.ID]).isdisjoint(b[laser.ID])
    # For each person, store mean X'X and X'y. Stage 37 gives each study equal weight.
    x = a[laser.FEATURES].clip(-8, 8).to_numpy()
    y = a.rating.to_numpy()
    people = a.groupby(laser.ID, sort=False).indices
    studies = a.groupby(laser.ID, sort=False).dataset.first()
    train = counts_by_study(studies, rng, DRAWS)
    size = np.array([len(i) for i in people.values()])
    weight = train / studies.map(studies.value_counts()).to_numpy()
    weight *= ((train @ size) / studies.nunique())[:, None]
    n = x.shape[1]
    xx = np.array([x[i].T @ x[i] / len(i) for i in people.values()])
    xy = np.array([x[i].T @ y[i] / len(i) for i in people.values()])
    gram = (weight @ xx.reshape(len(xx), -1)).reshape(-1, n, n)
    beta = np.linalg.solve(gram + 500 * np.eye(n), (weight @ xy)[..., None])[..., 0]
    np.testing.assert_allclose(beta[0], laser.train(a, laser.FEATURES), atol=1e-9)
    person, unique = pd.factorize(b[laser.ID])
    family = b.groupby(laser.ID).dataset.first().loc[unique]
    test = counts_by_study(family, rng, DRAWS)
    xb = b[laser.FEATURES].clip(-8, 8).to_numpy()
    rating = np.sign(b.rating.to_numpy())
    raw = np.sign(b.raw.to_numpy())
    study_weight = 1 / family.map(family.value_counts()).to_numpy()
    samples = []
    for w, freq in zip(beta, test):
        pred = np.sign(xb @ w)
        def by_person(values, keep):
            num = np.bincount(person[keep], values[keep], minlength=len(unique))
            den = np.bincount(person[keep], minlength=len(unique))
            return np.divide(num, den, out=np.zeros_like(num), where=den > 0), den > 0
        all_pairs = np.ones(len(b), dtype=bool)
        correct, _ = by_person((1 + pred * rating) / 2, all_pairs)
        simple, _ = by_person((1 + raw * rating) / 2, all_pairs)
        adjacent, ok = by_person((1 + pred * rating) / 2, b.epoch.values == 1)
        samples.append([np.average(correct, weights=freq),
                        np.average(correct - simple, weights=freq),
                        np.average(adjacent[ok], weights=freq[ok]),
                        np.average(correct, weights=freq * study_weight)])
    assert abs(samples[0][0] - .5791235363) < 1e-8
    return report("laser", dict(zip(["direction_half_credit", "gain_over_raw",
                                      "adjacent_half_credit", "equal_study_half_credit"],
                                     np.array(samples).T)))


def clinical_refits(rng):
    w, labels = rest.h.load()
    a = rest.summarize(w, 5).xs("ses-baseline", level=1).join(labels.prior.rename("actual"), how="inner")
    mx = pd.read_csv(rest.OUT / "mexico_windows.csv")
    y = pd.read_csv(rest.OUT / "mexico_labels.csv").set_index("participant").actual
    b = rest.summarize(mx[mx.start_s < 90], 5).xs("closed", level=1).join(y)
    assert (len(a), len(b)) == (41, 32) and set(a.index).isdisjoint(b.index)
    train = counts_by_study(np.zeros(len(a)), rng, DRAWS)
    test = counts_by_study(np.zeros(len(b)), rng, DRAWS)
    losses = {}
    for name, cols in rest.SETS.items():
        avg = train @ a.actual.values / len(a)
        pred = np.broadcast_to(avg[:, None], (len(avg), len(b))).copy()
        if cols:
            x = a[cols].values
            mu = train @ x / len(a)
            scale = np.sqrt(train @ (x*x) / len(a) - mu*mu)
            z = (x - mu[:, None]) / scale[:, None]
            xt = z.transpose(0, 2, 1) * train[:, None]
            coef = np.linalg.solve(xt @ z + 10*np.eye(len(cols)),
                                   xt @ (a.actual.values - avg[:, None])[..., None])
            pred += (((b[cols].values - mu[:, None]) / scale[:, None]) @ coef)[..., 0]
        pred = pred.clip(0, 10)
        np.testing.assert_allclose(pred[0], rest.predict(a, b, cols), atol=1e-9)
        losses[name] = (test * np.abs(pred - b.actual.values)).sum(1) / len(b)
    return report("rest", {"combined_mae": losses["combined"],
                           "combined_gain_over_mean": losses["control"] - losses["combined"],
                           "timing_gain_over_variance": losses["variance"] - losses["combined"]})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        results = pd.DataFrame(laser_refits(np.random.default_rng(40)) +
                               clinical_refits(np.random.default_rng(41)))
    results.to_csv(OUT / "results.csv", index=False)
    print(results.round(5).to_string(index=False))
