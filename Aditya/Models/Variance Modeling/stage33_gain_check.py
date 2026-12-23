"""Run after stage33_munich.py. Compare personal slope models and audit rating ranges."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from stage33_munich import OUT, ID, N, bounds, inputs, past_features

def verify():
    d = inputs().iloc[:60].copy()
    x = past_features(d)
    assert x.iloc[:4].isna().all().all()
    pd.testing.assert_frame_equal(x.iloc[:30], past_features(d.iloc[:30]))
    m = pd.read_csv(OUT / "validation.csv").set_index(["mode", "model"])
    assert abs(m.loc[("random", "personal5"), "mae"] - 1.226) < .001
    assert abs(m.loc[("random", "frozen"), "reading_mae"] - 2.807) < .001

def run():
    verify()
    rows = []
    for mode in ["past", "ordered", "random"]:
        d = pd.read_csv(OUT / f"predictions_{mode}.csv")
        assert d.groupby(ID).fold.nunique().max() == 1 and d.fold.nunique() == 5
        assert d.session.eq(2).all()
        for k in ["5", "10", "20"]:
            y, p = "rating" + k, "p" + k
            d["interaction"] = d.p * d[y]
            d["response_interaction"] = d.p * d[p]
            cols = [y, p, "p", "interaction", "response_interaction"]
            model = "gain" + k
            for fold in d.fold.unique():
                mask = d.fold.eq(fold)
                reg = LinearRegression().fit(d.loc[~mask, cols], d.loc[~mask, "rating"])
                d.loc[mask, model] = reg.predict(d.loc[mask, cols]).clip(0, 10)
        for label, part in [("all", d), ("0-3", d[d.rating <= 3]),
                            ("over3-6", d[d.rating.between(3, 6, inclusive="right")]),
                            ("over6", d[d.rating > 6])]:
            for model in ["local", "personal5", "personal10", "personal20", "gain5", "gain10", "gain20"]:
                ref = model.replace("gain", "personal") if model.startswith("gain") else "local"
                err = part[model] - part.rating
                loss = abs(err).groupby(part[ID]).mean()
                improvement = abs(part[ref]-part.rating).groupby(part[ID]).mean() - loss
                ci = bounds(np.random.default_rng(33).choice(improvement, (N, len(loss))).mean(1))
                rows.append(dict(mode=mode, band=label, model=model, people=len(loss), readings=len(part),
                                 observed=part.rating.mean(), predicted=part[model].mean(),
                                 under_by_two=(err <= -2).mean(), mae=loss.mean(), reference=ref,
                                 improvement=improvement.mean(), low=ci[0], high=ci[1]))
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "gain_and_ranges.csv", index=False)
    print(report.query("mode == 'past' and band in ['all','over6']").round(3).to_string(index=False))

if __name__ == "__main__":
    run()
