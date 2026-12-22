"""Validate exported EEG scores and compare the common Munich/Nickel doses."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

OUT = Path("stage28_comparison")
PEOPLE = "global_subject"
LEVEL = "intensity_level"
SCORE = "nurovo_ridge"
FEATURES = [f"{name}_z" for name in (
    "sensorimotor_alpha", "peak_alpha_freq", "alpha_envelope_cv", "frontal_alpha_asym",
    "sensorimotor_beta", "theta_cz", "midline_theta", "gamma_cz", "plv_theta",
    "plv_alpha", "plv_beta", "review_spectral_entropy", "response_variability",
    "n2p2_amplitude",
)]
BOOTSTRAPS = 12000


def read(folder, columns):
    return pd.read_csv(Path(folder) / "scored_trials_1s.csv", usecols=columns)


def predict(train, test, columns=FEATURES):
    features = train[columns]
    center = features.mean()
    scale = features.std().replace(0, 1)
    scaled_train = ((features - center) / scale).fillna(0)
    scaled_test = ((test[columns] - center) / scale).fillna(0)
    model = Ridge(alpha=1).fit(scaled_train, train[LEVEL])
    reference = model.predict(scaled_train)
    return 50 + 10 * (model.predict(scaled_test) - reference.mean()) / reference.std(ddof=1)


def refit(frame, columns=FEATURES):
    predictions = np.zeros((len(frame), 3))
    for rep in range(3):
        cv = GroupKFold(5, shuffle=True, random_state=23 + rep)
        for train, test in cv.split(frame, groups=frame[PEOPLE]):
            predictions[test, rep] = predict(frame.iloc[train], frame.iloc[test], columns)
    return predictions.mean(axis=1)


def measure(frame, levels, name, analysis, rng, endpoints=None):
    summary = frame.groupby([PEOPLE, LEVEL])[SCORE].agg(["count", "mean", "var"]).unstack()
    eligible = summary["count"].reindex(columns=levels).ge(8).all(axis=1)
    low, high = endpoints or (levels[0], levels[-1])
    columns = [low, high]
    means = summary["mean"].loc[eligible, columns].to_numpy()
    variances = summary["var"].loc[eligible, columns].to_numpy()
    n = len(means)
    draw = rng.integers(n, size=(BOOTSTRAPS, n))
    across = means.var(axis=0, ddof=1)
    simulated = means[draw].var(axis=1, ddof=1)
    across_boot = simulated[:, 1] / simulated[:, 0]
    valid = (variances > 0).all(axis=1)
    log_ratios = np.log(variances[valid, 1] / variances[valid, 0])
    within_draw = rng.integers(len(log_ratios), size=(BOOTSTRAPS, len(log_ratios)))
    within_boot = np.exp(log_ratios[within_draw].mean(axis=1))
    counts = summary["count"].loc[eligible, columns].to_numpy()
    corrected = across - (variances / counts).mean(axis=0)
    return dict(analysis=analysis, cohort=name, people=n, within_people=len(log_ratios),
                low_sd=np.sqrt(across[0]), high_sd=np.sqrt(across[1]), across=across[1] / across[0],
                across_low=np.quantile(across_boot, .025), across_high=np.quantile(across_boot, .975),
                within=np.exp(log_ratios.mean()), within_low=np.quantile(within_boot, .025),
                within_high=np.quantile(within_boot, .975),
                across_sampling_corrected=corrected[1] / corrected[0] if corrected[0] > 0 else np.nan), across_boot


def run():
    rng = np.random.default_rng(891)
    columns = [PEOPLE, LEVEL, SCORE]
    munich = read("stage25_munich", columns + ["session"] + FEATURES)
    nickel = read("stage26_nickel", columns + FEATURES)
    zhao = pd.read_csv("stage24_matched/zhao_stored_30hz_250hz_scored.csv",
                       usecols=[PEOPLE, LEVEL, "nurovo_common13"]).rename(columns={"nurovo_common13": SCORE})
    tiemann = read("stage23_bsv86", columns)
    coll = read("stage27_coll", columns)
    rows, contrasts = [], {}
    expected = pd.read_csv(OUT / "comparison_summary.csv").query("metric == 'score'").set_index("dataset")
    for name, frame, levels in (
        ("Zhao (30 Hz derivative)", zhao, [1, 2, 3]),
        ("bsv86 (Tiemann 2018)", tiemann, [1, 2, 3]),
        ("Munich visit 1", munich[munich.session == 1], [1, 2, 3, 4]),
        ("Munich visit 2", munich[munich.session == 2], [1, 2, 3, 4]),
        ("Nickel 2022", nickel, [1, 2]),
        ("ds006897 (Coll 2026)", coll, [1, 2]),
    ):
        row, sample = measure(frame, levels, name, "Full study range", rng)
        assert np.allclose([row["across"], row["within"]], expected.loc[name, ["across_ratio", "within_ratio"]].astype(float))
        assert row["people"] == expected.loc[name, "n_people"]
        rows.append(row)
        if name == "Nickel 2022":
            contrasts["Nickel"] = (row, sample)

    for cohort in (munich, nickel):
        discrepancy = np.max(np.abs(refit(cohort) - cohort[SCORE].to_numpy()))
        assert discrepancy < 1e-7, discrepancy

    matched = munich[munich[LEVEL].isin([2, 3])].copy()
    matched_refit = matched.assign(**{SCORE: refit(matched)})
    transferred_munich = matched.assign(**{SCORE: predict(nickel, matched)})
    transferred_nickel = nickel.assign(**{SCORE: predict(matched, nickel)})
    for visit in (1, 2):
        name = f"Munich visit {visit}"
        row, _ = measure(munich[munich.session == visit], [1, 2, 3, 4], name,
                         "Matched doses, saved scores", rng, endpoints=(2, 3))
        rows.append(row)
        row, samples = measure(matched_refit[matched_refit.session == visit], [2, 3],
                               name, "Matched doses, refit", rng)
        rows.append(row)
        contrasts[name] = (row, samples)
        rows.append(measure(transferred_munich[transferred_munich.session == visit], [2, 3],
                            name, "Cross-cohort score, trained on Nickel", rng)[0])
    rows.append(measure(transferred_nickel, [1, 2], "Nickel 2022",
                        "Cross-cohort score, trained on Munich", rng)[0])
    reference, boot_ref = contrasts.pop("Nickel")
    for name, (row, samples) in contrasts.items():
        low, high = np.quantile(samples / boot_ref, [.025, .975])
        pair = dict(analysis="Matched refit ratio divided by Nickel ratio", cohort=name,
                    across=row["across"] / reference["across"], across_low=low, across_high=high)
        rows.append(pair)
    return pd.DataFrame(rows)


def make_figure(results, exact_doses):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.25))
    fig.set_facecolor("#f6f8fb")
    full = results.query("analysis == 'Full study range'").set_index("cohort")
    full = full.rename(index={
        "Zhao (30 Hz derivative)": "Zhao (ordinal)", "bsv86 (Tiemann 2018)": "Tiemann",
        "Nickel 2022": "Nickel", "ds006897 (Coll 2026)": "Coll contact heat",
    })
    full = full.loc[["Zhao (ordinal)", "Munich visit 1", "Munich visit 2", "Nickel", "Tiemann", "Coll contact heat"]]
    matched = exact_doses.query("analysis == 'Matched doses, 13-feature refit'").set_index("cohort")
    matched = matched.rename(index={"Nickel 2022": "Nickel"}).loc[
        ["Zhao pooled", "ds005293", "ds005473", "Munich visit 1", "Munich visit 2", "Nickel"]
    ]
    panels = [
        (full, "Each cohort's lowest and highest levels"),
        (matched, "Same doses in Zhao, Munich, and Nickel"),
    ]
    colors = {"Zhao (ordinal)": "#3459a0", "Zhao pooled": "#3459a0",
              "ds005293": "#3459a0", "ds005473": "#3459a0", "Nickel": "#aa532a",
              "Tiemann": "#646f80", "Coll contact heat": "#646f80"}
    for ax, (data, title) in zip(axes, panels):
        ax.set_facecolor("#f6f8fb")
        ax.axvline(1, color="#7c8999", linestyle="--", linewidth=1)
        ax.set_xscale("log")
        ax.set_xlim(.78, 60)
        ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}×"))
        ax.minorticks_off()
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x", color="#dce3ec", linewidth=.6)
        ax.tick_params(axis="both", length=0)
        positions = np.arange(len(data))[::-1]
        ax.set_yticks(positions, data.index)
        ax.set_ylim(-.55, len(data) - .32)
        for y, (name, row) in zip(positions, data.iterrows()):
            color = colors.get(name, "#136974")
            ax.hlines(y, row.across_low, row.across_high, color=color, linewidth=3)
            ax.scatter(row.across, y, color=color, s=72, zorder=3, edgecolors="white", linewidths=1)
            ax.annotate(f"{row.across:.2f}×", xy=(row.across, y), xytext=(0, 8),
                        textcoords="offset points", ha="center", color=color, fontweight="bold")
        ax.set_title(title, loc="left", fontsize=13, pad=13, fontweight="bold")
    fig.text(.07, .92, "How much do EEG responses spread apart at higher doses?", fontsize=21,
             weight="bold", color="#15243b")
    fig.text(.07, .855, "Across-person variance at higher dose ÷ lower dose. A value of 1× means equal variance.",
             color="#43526a", fontsize=11)
    fig.text(.13, .213, "Historical Zhao row uses each person's observed dose endpoints.", fontsize=10, color="#43526a")
    fig.text(.13, .174, "Munich spans 2.5–4.0 J. Nickel spans 3.0–3.5 J.", fontsize=10, color="#43526a")
    fig.text(.61, .213, "All rows compare 3.0 and 3.5 J.", fontsize=10, color="#43526a")
    fig.text(.61, .174, "All models were refit on those doses with 13 common features.", fontsize=10, color="#43526a")
    fig.text(.07, .08, "Lines show 95% participant-bootstrap intervals on fixed held-out scores. Munich visits include many of the same people.",
             fontsize=10, color="#43526a")
    fig.subplots_adjust(left=.13, right=.96, top=.76, bottom=.27, wspace=.40)
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(OUT / "variance_exact_dose_comparison.pdf") as pdf:
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        mapping = make_dose_mapping(results, plt)
        pdf.savefig(mapping, facecolor=mapping.get_facecolor())
        all_datasets = make_all_dataset_mapping(plt)
        pdf.savefig(all_datasets, facecolor=all_datasets.get_facecolor())
        zhao_page = make_zhao_exact_page(exact_doses, plt)
        pdf.savefig(zhao_page, facecolor=zhao_page.get_facecolor())
    plt.close(fig)
    plt.close(mapping)
    plt.close(all_datasets)
    plt.close(zhao_page)


def make_dose_mapping(results, plt):
    """Show the dose-by-dose ratios and the common-dose refit."""
    per_level = pd.read_csv(OUT / "comparison_per_level_spread.csv")
    variance = per_level.query("metric == 'score'").pivot(
        index="dataset", columns="intensity_level", values="between_variance"
    )
    cohorts = ["Munich visit 1", "Munich visit 2", "Nickel 2022"]
    munich = variance.loc[cohorts[:2], [1, 2, 3, 4]].to_numpy()
    nickel = variance.loc[cohorts[2], [1, 2]].to_numpy()
    steps = munich[:, 1:] / munich[:, :-1]
    full = munich[:, -1] / munich[:, 0]
    common_nickel = nickel[1] / nickel[0]
    fmt = lambda value: f"{value:.2f}×"
    body = [
        ["2.5 → 3.0 J", fmt(steps[0, 0]), fmt(steps[1, 0]), "—"],
        ["3.0 → 3.5 J", fmt(steps[0, 1]), fmt(steps[1, 1]), fmt(common_nickel)],
        ["3.5 → 4.0 J", fmt(steps[0, 2]), fmt(steps[1, 2]), "—"],
        ["2.5 → 4.0 J", fmt(full[0]), fmt(full[1]), "—"],
    ]

    fig = plt.figure(figsize=(13, 6.25), facecolor="#f6f8fb")
    ink, muted = "#15243b", "#43526a"
    fig.text(.07, .92, "How Munich and Nickel line up dose by dose", fontsize=21,
             weight="bold", color=ink)
    fig.text(.07, .86, "Each cell divides the across-person variance at the higher dose by the variance at the lower dose.",
             fontsize=11, color=muted)
    ax = fig.add_axes([.07, .42, .86, .36])
    ax.axis("off")
    table = ax.table(cellText=body, colLabels=["Dose step", *cohorts], cellLoc="left",
                     colLoc="left", bbox=[0, 0, 1, 1], colWidths=[.29, .24, .24, .23])
    table.auto_set_font_size(False)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#dce3ec")
        cell.set_linewidth(.7)
        cell.set_facecolor({0: "#e7edf5", 2: "#dceeed"}.get(row, "white"))
        cell.get_text().set_color(ink)
        cell.get_text().set_fontsize(11)
        cell.get_text().set_weight("bold" if row in (0, 2) else "normal")

    fig.text(.07, .355, "The full Munich ratio multiplies the three adjacent steps.",
             fontsize=12, weight="bold", color=ink)
    fig.text(.07, .307, f"Visit 1: {steps[0, 0]:.2f} × {steps[0, 1]:.2f} × {steps[0, 2]:.2f} ≈ {fmt(full[0])}",
             fontsize=11, color=muted)
    matched = results.query("analysis == 'Matched doses, refit'").set_index("cohort")
    matched_v1, matched_v2 = matched.loc[cohorts[:2], "across"]
    fig.text(.07, .227, "After refitting Munich on only 3.0 and 3.5 J",
             fontsize=12, weight="bold", color=ink)
    fig.text(.07, .178,
             f"Munich visit 1: {fmt(matched_v1)}     Munich visit 2: {fmt(matched_v2)}     Nickel: {fmt(common_nickel)}",
             fontsize=12, color="#136974", weight="bold")
    fig.text(.07, .08, "The table uses the original held-out scores. A dash means Nickel did not test that dose comparison.",
             fontsize=10, color=muted)
    return fig


def make_all_dataset_mapping(plt):
    """Map adjacent intensity steps to the endpoint ratio for every cohort."""
    spread = pd.read_csv(OUT / "comparison_per_level_spread.csv").query("metric == 'score'")
    cohorts = [
        ("Munich visit 1", "Munich visit 1", "2.5 / 3.0 / 3.5 / 4.0 J"),
        ("Munich visit 2", "Munich visit 2", "2.5 / 3.0 / 3.5 / 4.0 J"),
        ("Nickel 2022", "Nickel", "3.0 / 3.5 J"),
        ("bsv86 (Tiemann 2018)", "Tiemann", "Calibrated low / middle / high"),
        ("ds006897 (Coll 2026)", "Coll contact heat", "Calibrated cooler / hotter"),
    ]
    formats = {
        "Across people · variance of participant-average scores": ("between_variance", False),
        "Within people · geometric mean of participant trial-variance ratios": ("within_geomean_sd", True),
    }
    ink, muted = "#15243b", "#43526a"
    fig = plt.figure(figsize=(13, 6.25), facecolor="#f6f8fb")
    fig.text(.07, .93, "Variance by intensity step in Munich, Nickel, Tiemann, and Coll",
             fontsize=21, weight="bold", color=ink)
    fig.text(.07, .877, "Compare adjacent levels within a study. The full-range ratio is the product of those steps.",
             fontsize=11, color=muted)
    headers = ["Cohort", "Levels, in order", "1 → 2", "2 → 3", "3 → 4", "Highest ÷ lowest"]
    for (title, (column, squared)), bottom in zip(formats.items(), [.51, .18]):
        body = []
        for key, name, levels in cohorts:
            rows = spread[spread.dataset == key].sort_values("intensity_level")
            values = rows[column].to_numpy()
            if squared:
                values = values ** 2
            adjacent = [f"{x:.2f}×" for x in values[1:] / values[:-1]]
            adjacent += ["—"] * (3 - len(adjacent))
            body.append([name, levels, *adjacent, f"{values[-1] / values[0]:.2f}×"])
        fig.text(.07, bottom + .278, title, fontsize=12, weight="bold", color=ink)
        ax = fig.add_axes([.07, bottom, .86, .251])
        ax.axis("off")
        table = ax.table(cellText=body, colLabels=headers, cellLoc="left", colLoc="left",
                         bbox=[0, 0, 1, 1], colWidths=[.15, .33, .10, .10, .10, .22])
        table.auto_set_font_size(False)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#dce3ec")
            cell.set_linewidth(.65)
            cell.set_facecolor("#e7edf5" if row == 0 else "#f0f4fa" if col == 5 else "white")
            cell.get_text().set_color(ink)
            cell.get_text().set_fontsize(10)
            cell.get_text().set_weight("bold" if row == 0 or col == 5 else "normal")
    fig.text(.07, .125, "Tiemann uses personal laser levels. Page 4 shows the exact dose mapping for both Zhao cohorts.",
             fontsize=10, color=muted)
    fig.text(.07, .092, "Coll uses two individually calibrated contact temperatures. Page 2 compares the same physical doses in Munich and Nickel.",
             fontsize=10, color=muted)
    fig.text(.07, .059, "Ratios use the original held-out scores. Page 1 shows uncertainty for the across-person endpoint results.",
             fontsize=10, color=muted)
    return fig


COMMON_FEATURES = [f for f in FEATURES if f != "gamma_cz_z"]


def zhao_feature_trials():
    columns = COMMON_FEATURES
    source = pd.read_csv("stage24_matched/zhao_measurements.csv")
    zhao = source.loc[source.condition.eq("stored_30hz_250hz")].copy()
    zhao[LEVEL] = zhao["laser_power"]
    for col in columns:
        base_name = col.removesuffix("_z").removeprefix("review_")
        baseline = zhao[base_name + "_baseline"]
        sd = baseline.groupby(zhao[PEOPLE]).transform("std").replace(0, np.nan)
        zhao[col] = (zhao[base_name + "_response"] - baseline) / sd
    return zhao


def zhao_exact_doses():
    columns = COMMON_FEATURES
    zhao = zhao_feature_trials()
    rng = np.random.default_rng(6035)
    exact = [3.0, 3.5]
    zhao[SCORE] = refit(zhao, columns)
    zhao_match = zhao[zhao[LEVEL].isin(exact)].copy()
    zhao_match[SCORE] = refit(zhao_match, columns)
    rows = []
    for cohort, frame in zhao.groupby("dataset"):
        counts = frame.groupby([PEOPLE, LEVEL]).size().unstack(fill_value=0)
        dose_pairs = set()
        for _, person_counts in counts.iterrows():
            observed = person_counts.index[person_counts.gt(0)].sort_values()
            dose_pairs.update(zip(observed[:-1], observed[1:]))
        dose_pairs.add(tuple(exact))
        for low, high in sorted(dose_pairs):
            n = int(counts[[low, high]].ge(8).all(axis=1).sum())
            if n >= 10:
                row, _ = measure(frame, [low, high], cohort, "Full-grid score, adjacent doses", rng)
            else:
                row = dict(analysis="Full-grid score, adjacent doses", cohort=cohort, people=n)
            rows.append(dict(low_j=low, high_j=high, **row))
    for cohort, frame in [*zhao_match.groupby("dataset"), ("Zhao pooled", zhao_match)]:
        row, _ = measure(frame, exact, cohort, "Matched doses, 13-feature refit", rng)
        rows.append(dict(low_j=exact[0], high_j=exact[1], **row))
    for name, frame, levels in (
        ("Munich", read("stage25_munich", [PEOPLE, LEVEL, "session", *columns]), [2, 3]),
        ("Nickel 2022", read("stage26_nickel", [PEOPLE, LEVEL, *columns]), [1, 2]),
    ):
        frame = frame[frame[LEVEL].isin(levels)].copy()
        frame[SCORE] = refit(frame, columns)
        batches = [(f"Munich visit {visit}", part) for visit, part in frame.groupby("session")] if name == "Munich" else [(name, frame)]
        for cohort, part in batches:
            row, _ = measure(part, levels, cohort, "Matched doses, 13-feature refit", rng)
            rows.append(dict(low_j=exact[0], high_j=exact[1], **row))
    return pd.DataFrame(rows)


def make_zhao_exact_page(exact_doses, plt):
    grid = exact_doses.query("analysis == 'Full-grid score, adjacent doses'")
    fig = plt.figure(figsize=(13, 6.25), facecolor="#f6f8fb")
    ink, muted = "#15243b", "#43526a"
    fig.text(.07, .93, "Zhao variance across recorded laser energies", fontsize=21,
             weight="bold", color=ink)
    fig.text(.07, .875, "Each row pairs people who received both exact doses. Eligible participants can differ by row.",
             fontsize=11, color=muted)
    max_rows = grid.groupby("cohort").size().max()
    for left, cohort in zip([.07, .52], ["ds005293", "ds005473"]):
        rows = grid[grid.cohort.eq(cohort)]
        fig.text(left, .80, cohort, fontsize=13, weight="bold", color=ink)
        body = []
        for row in rows.itertuples():
            edge = f"{row.low_j:g} → {row.high_j:g} J"
            across = f"{row.across:.2f}×" if np.isfinite(row.across) else "—"
            within = f"{row.within:.2f}×" if np.isfinite(row.within) else "—"
            body.append([edge, str(row.people), across, within])
        height = .57 * (len(body) + 1) / (max_rows + 1)
        ax = fig.add_axes([left, .765 - height, .41, height])
        ax.axis("off")
        table = ax.table(cellText=body, colLabels=["Dose step", "People", "Across people", "Within person"],
                         bbox=[0, 0, 1, 1], cellLoc="left", colLoc="left", colWidths=[.28, .16, .28, .28])
        table.auto_set_font_size(False)
        for (i, _), cell in table.get_celld().items():
            cell.set_edgecolor("#dce3ec")
            cell.set_linewidth(.6)
            shared = i > 0 and body[i - 1][0] == "3 → 3.5 J"
            cell.set_facecolor("#e7edf5" if i == 0 else "#dceeed" if shared else "white")
            cell.get_text().set_color(ink)
            cell.get_text().set_fontsize(9)
            cell.get_text().set_weight("bold" if i == 0 or shared else "normal")
    fig.text(.07, .13, "Ratios use a score fit on all available energies. Page 1 separately refits the 3.0 and 3.5 J comparison.",
             fontsize=10, color=muted)
    fig.text(.07, .091, "Each person needed at least eight trials per dose. A dash marks contrasts with fewer than ten eligible people.",
             fontsize=10, color=muted)
    fig.text(.07, .052, "Steps are adjacent on at least one participant's observed dose grid, plus the shared 3.0 → 3.5 J comparison.",
             fontsize=10, color=muted)
    return fig


def protocol_trials():
    columns = [PEOPLE, LEVEL, "study", "cohort", "position", *COMMON_FEATURES]
    zhao = zhao_feature_trials().rename(columns={"dataset": "cohort"})
    zhao["study"] = "Zhao"
    zhao["position"] = session_position(zhao, "epoch", [PEOPLE])
    munich = read("stage25_munich", [PEOPLE, "session", "trial_order", "laser_energy_j", *COMMON_FEATURES])
    munich[LEVEL] = munich["laser_energy_j"]
    munich["study"] = "Munich"
    munich["cohort"] = "Munich visit " + munich.session.astype(str)
    munich["position"] = session_position(munich, "trial_order", [PEOPLE, "session"])
    nickel = read("stage26_nickel", [PEOPLE, "epoch", "laser_energy_j", *COMMON_FEATURES])
    nickel[LEVEL] = nickel["laser_energy_j"]
    nickel["study"] = "Nickel"
    nickel["cohort"] = "Nickel"
    nickel["position"] = session_position(nickel, "epoch", [PEOPLE])
    trials = pd.concat([frame[columns] for frame in (zhao, munich, nickel)], ignore_index=True)
    return trials[trials[LEVEL].isin([3.0, 3.5])].reset_index(drop=True)


def session_position(frame, order, groups):
    bounds = frame.groupby(groups)[order]
    begin, end = bounds.transform("min"), bounds.transform("max")
    return (frame[order] - begin) / (end - begin).replace(0, np.nan)


def frozen_score(train, test):
    features = train[COMMON_FEATURES]
    center = features.mean()
    scale = features.std().replace(0, 1)
    x_train = ((features - center) / scale).fillna(0)
    x_test = ((test[COMMON_FEATURES] - center) / scale).fillna(0)
    # Equal study, participant, and dose weight when both doses are available.
    trials_per_group = train.groupby(["study", PEOPLE, LEVEL])[LEVEL].transform("size")
    people_per_study = train.groupby("study")[PEOPLE].transform("nunique")
    weight = 1 / (trials_per_group * people_per_study)
    model = Ridge(alpha=1).fit(x_train, train[LEVEL], sample_weight=weight / weight.mean())
    reference = model.predict(x_train)
    return 50 + 10 * (model.predict(x_test) - reference.mean()) / reference.std(ddof=1)


def at_mid_session(frame):
    frame = frame.copy()
    # Estimate dose-specific timing effects within each person; use a shared session midpoint.
    for _, trials in frame.groupby(LEVEL):
        t = trials["position"] - 0.5
        design = pd.DataFrame({"linear": t, "quadratic": t ** 2}, index=trials.index)
        centered = design - design.groupby(trials[PEOPLE]).transform("mean")
        y = trials[SCORE] - trials.groupby(PEOPLE)[SCORE].transform("mean")
        beta = np.linalg.lstsq(centered, y, rcond=None)[0]
        frame.loc[trials.index, SCORE] = trials[SCORE] - design @ beta
    return frame


def protocol_ratio(frame, rng):
    pair = frame.groupby([PEOPLE, LEVEL])[SCORE].agg(["mean", "var", "count"]).unstack()
    ok = pair["count"].reindex(columns=[3.0, 3.5]).ge(8).all(axis=1)
    means = pair["mean"].loc[ok].to_numpy()
    mean_noise = (pair["var"].loc[ok] / pair["count"].loc[ok]).to_numpy()
    variance = means.var(axis=0, ddof=1)
    corrected = variance - mean_noise.mean(axis=0)
    draw = rng.integers(len(means), size=(12000, len(means)))
    boot = means[draw].var(axis=1, ddof=1)
    corrected_boot = boot - mean_noise[draw].mean(axis=1)
    valid = (corrected_boot > 0).all(axis=1)
    interval = np.quantile(boot[:, 1] / boot[:, 0], [.025, .975])
    adjusted_draws = np.divide(corrected_boot[:, 1], corrected_boot[:, 0],
                               out=np.full(len(draw), np.nan), where=valid)
    adjusted_ci = np.nanquantile(adjusted_draws, [.025, .975])
    return dict(n_people=len(means), variance_ratio=variance[1] / variance[0],
                ci_low=interval[0], ci_high=interval[1],
                sampling_adjusted_ratio=corrected[1] / corrected[0] if (corrected > 0).all() else np.nan,
                adjusted_ci_low=adjusted_ci[0], adjusted_ci_high=adjusted_ci[1],
                valid_adjusted_bootstrap=valid.mean()), (boot[:, 1] / boot[:, 0], adjusted_draws)


def protocol_comparison():
    trials = protocol_trials()
    rng = np.random.default_rng(421)
    participant_groups = trials.assign(
        split_group=trials["cohort"].where(trials.study.eq("Zhao"), trials["study"])
    )[["split_group", PEOPLE]].drop_duplicates()
    training = set()
    for _, group in participant_groups.groupby("split_group"):
        people = np.sort(group[PEOPLE].to_numpy())
        training.update(rng.permutation(people)[:len(people) // 2])
    in_training = trials[PEOPLE].isin(training)
    rows, resamples = [], {}
    for split, mask in [("A", in_training), ("B", ~in_training)]:
        train, test = trials[mask], trials[~mask].copy()
        for source in ("Pooled", "Munich", "Nickel", "Zhao"):
            test[SCORE] = frozen_score(train if source == "Pooled" else train[train.study.eq(source)], test)
            for name, frame in [*test.groupby("cohort"), ("Zhao pooled", test[test.study.eq("Zhao")])]:
                for timing, adjusted in [("Observed", frame), ("Mid-session", at_mid_session(frame))]:
                    row, samples = protocol_ratio(adjusted, rng)
                    rows.append(dict(split=split, score_training=source, cohort=name, timing=timing, **row))
                    resamples.setdefault((source, name, timing), []).append((row, samples))
    for (source, name, timing), halves in resamples.items():
        weights = [row["n_people"] for row, _ in halves]
        combined = dict(split="Combined", score_training=source, cohort=name, timing=timing,
                        n_people=sum(weights))
        for index, (metric, endpoints) in enumerate((
            ("variance_ratio", ("ci_low", "ci_high")),
            ("sampling_adjusted_ratio", ("adjusted_ci_low", "adjusted_ci_high")),
        )):
            # Combine on the log scale so the score scaling can differ between splits.
            point_values = [row[metric] for row, _ in halves]
            draws = [samples[index] for _, samples in halves]
            combined[metric] = np.exp(np.average(np.log(point_values), weights=weights))
            boot = np.exp(np.average(np.log(draws), weights=weights, axis=0))
            combined[endpoints[0]], combined[endpoints[1]] = np.nanquantile(boot, [.025, .975])
        combined["valid_adjusted_bootstrap"] = np.isfinite(boot).mean()
        rows.append(combined)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--protocol", action="store_true")
    args = parser.parse_args()
    if args.protocol:
        protocol = protocol_comparison()
        print(protocol.query("split == 'Combined' and score_training == 'Pooled'").round(3).to_string(index=False))
        if args.write:
            protocol.to_csv(OUT / "protocol_adjusted_variance.csv", index=False)
        raise SystemExit(0)
    result = run()
    exact_doses = zhao_exact_doses()
    print(exact_doses.query("analysis == 'Matched doses, 13-feature refit'").round(3).to_string(index=False))
    if args.write:
        exact_doses.to_csv(OUT / "zhao_exact_dose_variance.csv", index=False)
        make_figure(result, exact_doses)
