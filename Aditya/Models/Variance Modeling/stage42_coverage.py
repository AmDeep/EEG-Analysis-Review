"""Compare agreement with equally selective single-feature ranking."""

import numpy as np
import pandas as pd

from stage42_raw import ID, OUT, base, raw_pairs
from stage40_refit import counts_by_study


def strongest(values, k):
    order = np.argsort(-np.abs(np.asarray(values)), kind="stable")
    return order[:k]


def individual(d):
    rows = []
    for person, g in d.groupby(ID):
        amp, sd, y = (g[col].values for col in ("amp","sd","rating"))
        agree = np.flatnonzero(amp*sd > 0)
        k = len(agree)
        if not k:
            continue
        def direction(signal, ix):
            return (1+np.sign(signal[ix])*np.sign(y[ix])).mean()/2
        rows.append(dict(person=person, study=g.dataset.iat[0], pairs=k, total=len(g),
                         agreement=direction(amp,agree), strong_amp=direction(amp,strongest(amp,k)),
                         strong_sd=direction(sd,strongest(sd,k)), all_amp=direction(amp,slice(None))))
    return pd.DataFrame(rows)


def evaluate(name, people):
    w = counts_by_study(people.study,np.random.default_rng(43),5000)
    rows = []
    for compare in ["strong_amp","strong_sd","all_amp"]:
        difference = people.agreement - people[compare]
        gain = w @ difference.values / len(people)
        lo,hi = np.percentile(gain[1:], [2.5,97.5])
        rows.append(dict(study=name,people=len(people),kept=people.pairs.sum(),eligible=people.total.sum(),
                         agreement=people.agreement.mean(),reference=compare,score=people[compare].mean(),
                         gain=gain[0],low=lo,high=hi))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    a = individual(raw_pairs(base.zhao()))
    b = pd.concat([individual(raw_pairs(base.training_data(n).assign(dataset=n)))
                   for n in ("Munich","Nickel","Tiemann")],ignore_index=True)
    rows = evaluate("Zhao",a)+evaluate("three_laser",b)
    for name,g in pd.concat([a,b],ignore_index=True).groupby("study"):
        rows.extend(evaluate(name,g))
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"equal_coverage.csv",index=False)
    print(results.head(6).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
