"""Analyze matched final filtering and fixed published response windows."""
import json
import os
import argparse
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "stage24_matched"
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from plots import BLUE, ORANGE, INK_MUTED, SURFACE
from stage23_bsv86_analysis import variance_table, adjust_order
from stage24_matched_measurements import REVIEW_COLS
import stage18_review_feature_score as review

METRICS = ["std_delta_abs", "n2_magnitude_uv", "p2_mean_uv", "n2p2_mean_uv",
           "n2p2_mean_delta_uv", "legacy_n2p2_delta_uv"]
GAMMA = ["legacy_gamma_logratio", "gamma7090_cz_logratio", "gamma7090_roi_logratio", "gamma7090_roi_delta",
         "gamma7090_roi_response", "gamma7090_roi_baseline"]


def normalize_review(d):
    d = d.copy()
    for f in review.FEATURES:
        b, r = d[f+"_baseline"], d[f+"_response"]
        sd = b.groupby(d.global_subject).transform("std")
        d[f+"_z"] = ((r-b)/sd).replace([np.inf,-np.inf],np.nan)
    return d


def select_three(d):
    """Low, nearest-to-midrange, high observed energy per Zhao participant.

    Selection uses energies alone and preserves all repeats at selected energies.
    These ranks harmonize the number of categories, not the physical dose range.
    """
    parts, mapping = [], []
    for person, g in d.groupby("global_subject"):
        levels = np.sort(g.laser_power.dropna().unique())
        if len(levels) < 3:
            continue
        middle = min(levels[1:-1], key=lambda x: abs(x-(levels[0]+levels[-1])/2))
        chosen = [levels[0], middle, levels[-1]]
        h = g[g.laser_power.isin(chosen)].copy()
        h["intensity_level"] = h.laser_power.map(dict(zip(chosen, [1,2,3])))
        parts.append(h)
        mapping.append(dict(global_subject=person, low_j=chosen[0], middle_j=chosen[1], high_j=chosen[2]))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(mapping)


def grouped_score(d, cols):
    y = d.intensity_level.to_numpy(float)
    all_predictions = []
    for repeat in range(3):
        pred = np.zeros(len(d))
        for tr, te in GroupKFold(n_splits=5, shuffle=True, random_state=23+repeat).split(d,y,d.global_subject):
            train = d.iloc[tr][cols]
            mu, sd = train.mean(), train.std().replace(0,1)
            xt, xe = ((train-mu)/sd).fillna(0), ((d.iloc[te][cols]-mu)/sd).fillna(0)
            model = Ridge(alpha=1).fit(xt,y[tr])
            ref = model.predict(xt)
            pred[te] = 50+10*(model.predict(xe)-ref.mean())/max(ref.std(ddof=1),1e-12)
        all_predictions.append(pred)
    return np.mean(all_predictions, axis=0)


def summarize_scores(d, cols, cohort, condition):
    rows = []
    for c in cols:
        within = []
        for _,g in d.groupby("global_subject"):
            within.append(stats.spearmanr(g[c],g.intensity_level).statistic)
        rows.append(dict(cohort=cohort,condition=condition,score=c,n_trials=len(d),n_subjects=d.global_subject.nunique(),
                         pearson_r=stats.pearsonr(d[c],d.intensity_level).statistic,
                         within_person_rho=float(np.nanmean(within))))
    return rows


def trend_stats(d, cols, cohort, condition):
    rows=[]
    for c in cols:
        person=d.groupby(["global_subject","intensity_level"])[c].mean().unstack().reindex(columns=[1,2,3]).dropna()
        diff=person[3]-person[1]
        test=stats.ttest_1samp(diff,0)
        half=stats.t.ppf(.975,len(diff)-1)*stats.sem(diff)
        rows.append(dict(cohort=cohort,condition=condition,metric=c,n_subjects=len(diff),
                         low_mean=person[1].mean(),middle_mean=person[2].mean(),high_mean=person[3].mean(),
                         high_minus_low=diff.mean(),difference_ci_low=diff.mean()-half,difference_ci_high=diff.mean()+half,
                         paired_mean_p=test.pvalue,fraction_increasing=float((diff>0).mean())))
    result=pd.DataFrame(rows)
    result["paired_mean_q"]=multipletests(result.paired_mean_p.fillna(1),method="fdr_bh")[1]
    return result


def line(ax,d,metric,label,color,level="intensity_level"):
    person=d.groupby(["global_subject",level])[metric].mean().reset_index()
    g=person.groupby(level)[metric].agg(["mean","sem"])
    ax.errorbar(g.index,g["mean"],yerr=g["sem"],fmt="o-",lw=2,color=color,capsize=3,label=label)
    return person


def correlation_bootstrap(d, cols):
    """Conditional uncertainty of fixed OOF predictions; resample entire people."""
    sums=[]
    for _,g in d.groupby("global_subject"):
        y=g.intensity_level.to_numpy()
        row=[len(g),y.sum(),(y*y).sum()]
        for c in cols:
            x=g[c].to_numpy()
            row.extend([x.sum(),(x*x).sum(),(x*y).sum()])
        sums.append(row)
    a=np.array(sums)
    draw=np.random.default_rng(24).integers(0,len(a),size=(4999,len(a)))
    totals=a[draw].sum(axis=1)
    n,sy,sy2=totals[:,:3].T
    rs=[]
    for j,c in enumerate(cols):
        sx,sx2,sxy=totals[:,3+j*3:6+j*3].T
        rs.append((sxy-sx*sy/n)/np.sqrt((sx2-sx*sx/n)*(sy2-sy*sy/n)))
    rows=[]
    for c,r in zip(cols,rs):
        lo,hi=np.quantile(r,[.025,.975])
        rows.append(dict(score=c,correlation_ci_low=lo,correlation_ci_high=hi))
    difference=rs[-1]-rs[0]
    return pd.DataFrame(rows),np.quantile(difference,[.025,.975])


def make_plots(bsv,zhao,score_summary,scored):
    native=bsv[(bsv.condition=="native_500hz") & bsv.qc_keep]
    common=bsv[(bsv.condition=="matched_30hz_250hz") & bsv.qc_keep]
    zcommon=zhao[zhao.condition=="matched_30hz_250hz"]
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for condition,label,color in [("native_500hz","Original bandwidth",BLUE),
                                   ("matched_30hz_500hz","1–30 Hz, 500 Hz sampling",ORANGE),
                                   ("matched_30hz_250hz","1–30 Hz, 250 Hz sampling","#38866b")]:
        part=bsv[(bsv.condition==condition) & bsv.qc_keep]
        line(axes[0,0],part,"std_delta_abs",label,color)
    axes[0,0].set(title="Does filtering recover the voltage-SD trend?",ylabel="Response − baseline SD (µV)")
    for c,label,color in [("n2_magnitude_uv","N2 magnitude (180–210 ms)",BLUE),
                           ("p2_mean_uv","P2 mean (290–320 ms)",ORANGE),
                           ("n2p2_mean_uv","P2 minus N2 window means","#38866b")]:
        line(axes[0,1],native,c,label,color)
    axes[0,1].set(title="Fixed ERP windows in the new dataset",ylabel="Baseline-corrected amplitude (µV)")
    for c,label,color in [("legacy_gamma_logratio","Old: 30–80 Hz, Cz, 1 second",INK_MUTED),
                           ("gamma7090_cz_logratio","70–90 Hz, Cz, 150–350 ms",BLUE),
                           ("gamma7090_roi_logratio","70–90 Hz, Cz/FCz/C2, 150–350 ms",ORANGE)]:
        line(axes[1,0],native,c,label,color)
    axes[1,0].set(title="Does a focused gamma measurement help?",ylabel="log10(response power / baseline power)")
    order=["nurovo_original14","nurovo_common13","nurovo_erp","nurovo_erp_gamma","nurovo_erp_gamma_baseline_z"]
    g=score_summary[(score_summary.cohort=="bsv86") & (score_summary.condition=="native_500hz")].set_index("score").loc[order]
    axes[1,1].bar(np.arange(5),g.pearson_r,color=[INK_MUTED,BLUE,"#38866b",ORANGE,"#8059a5"],alpha=.85)
    axes[1,1].errorbar(np.arange(5),g.pearson_r,yerr=np.vstack([g.pearson_r-g.correlation_ci_low,g.correlation_ci_high-g.pearson_r]),fmt="none",color="black",capsize=4)
    axes[1,1].axhline(0,color=INK_MUTED,lw=.8)
    axes[1,1].set(xticks=np.arange(5),xticklabels=["Original 14","Common 13","ERP","ERP + gamma","ERP + gamma\nbaseline SD"],
                  title="Held-out participant prediction of intensity",ylabel="Pearson r (95% participant-bootstrap CI)")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(True,alpha=.35,lw=.6)
    for ax in [axes[0,0],axes[0,1],axes[1,0]]:
        ax.set(xticks=[1,2,3],xticklabels=["Low","Medium","High"],xlabel="Personalized stimulus level")
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle("Why the new dataset differs: filtering and measurement follow-up",fontsize=16)
    fig.tight_layout(rect=[0,.04,1,.95])
    fig.text(.5,.015,"bsv86: same retained trials and original artifact correction · ERP/gamma windows fixed from the paper · Follow-up analyses are exploratory",ha="center",fontsize=9,color=INK_MUTED)
    for ext in ["png","pdf"]:
        fig.savefig(OUT/f"filtering_and_targeted_results.{ext}",dpi=180,facecolor=SURFACE)
    plt.close(fig)
    spread=pd.read_csv(OUT/"per_level_spread.csv")
    spread=spread[spread.analysis=="bsv86:native_500hz:primary"]
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for c,label,color in [("nurovo_original14","Original 14",INK_MUTED),
                           ("nurovo_erp_gamma","Focused ERP + gamma",ORANGE),
                           ("nurovo_erp_gamma_baseline_z","Focused + baseline SD","#8059a5")]:
        h=spread[spread.metric==c].sort_values("intensity_level")
        for ax,col in zip(axes,["subject_mean","between_sd","within_median_sd"]):
            ax.plot(h.intensity_level,h[col],"o-",color=color,lw=2,label=label)
    for ax,title in zip(axes,["Mean score","Across-person SD of level means","Median within-person trial SD"]):
        ax.set(title=title,xticks=[1,2,3],xticklabels=["Low","Medium","High"],xlabel="Personalized stimulus level")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.25)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Mean response and spread are different questions — focused-score follow-up",fontsize=14)
    fig.tight_layout(rect=[0,.08,1,.92])
    fig.text(.5,.025,"50 participants with at least 8 trials per level · Lines are descriptive; participant-bootstrap ratio intervals are in variance_comparison.csv",ha="center",fontsize=9,color=INK_MUTED)
    for ext in ["png","pdf"]:
        fig.savefig(OUT/f"targeted_score_spread.{ext}",dpi=180,facecolor=SURFACE)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for row,(metric,title) in enumerate([("std_delta_abs","Voltage-SD change"),("n2p2_mean_uv","P2 minus N2 window means")]):
        for col,(d,level,name) in enumerate([(common,"intensity_level","New dataset: bsv86"),(zcommon,"laser_power","Zhao: within-person cohorts")]):
            person=d.groupby(["global_subject",level])[metric].mean().reset_index()
            for _,g in person.groupby("global_subject"):
                axes[row,col].plot(g[level],g[metric],color=INK_MUTED,alpha=.15,lw=.7)
            line(axes[row,col],d,metric,"Participant mean ± SE",BLUE,level)
            axes[row,col].set(title=f"{name} — {title}",ylabel="µV",xlabel="Personalized stimulus level" if col==0 else "Laser energy (J)")
            if col==0:
                axes[row,col].set(xticks=[1,2,3],xticklabels=["Low","Medium","High"])
            axes[row,col].spines[["top","right"]].set_visible(False)
            axes[row,col].grid(alpha=.3)
    fig.suptitle("Common final 1–30 Hz filter, 250 Hz sampling, Cz measurements",fontsize=15)
    fig.tight_layout(rect=[0,.06,1,.95])
    fig.text(.5,.02,"Physical stimulus ranges and earlier artifact cleaning are NOT matched. Shared final processing alone cannot establish a biological cause.",ha="center",fontsize=9,color=INK_MUTED)
    for ext in ["png","pdf"]:
        fig.savefig(OUT/f"matched_dataset_trends.{ext}",dpi=180,facecolor=SURFACE)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch",action="store_true")
    args=ap.parse_args()
    while not (OUT/"measurement_methods.json").exists():
        if not args.watch:
            raise SystemExit("Run stage24_matched_measurements.py first")
        time.sleep(10)
    bsv=pd.read_csv(OUT/"bsv86_measurements.csv")
    zhao=pd.read_csv(OUT/"zhao_measurements.csv")
    variance,levels,trends,score_rows=[],[],[],[]
    native_scored=None
    with threadpool_limits(limits=2):
        for cohort,source in [("bsv86",bsv),("zhao",zhao)]:
            for condition,part in source.groupby("condition"):
                if cohort=="bsv86":
                    d=part[part.qc_keep].copy().reset_index(drop=True)
                else:
                    d,mapping=select_three(part)
                    mapping.to_csv(OUT/"zhao_selected_energy_levels.csv",index=False)
                d=normalize_review(d)
                d["nurovo_common13"]=grouped_score(d,REVIEW_COLS)
                d["nurovo_erp"]=grouped_score(d,["n2_magnitude_uv","p2_mean_uv"])
                scorecols=["nurovo_common13","nurovo_erp"]
                metrics=list(METRICS)
                if cohort=="bsv86" and condition=="native_500hz":
                    d["nurovo_erp_gamma"]=grouped_score(d,["n2_magnitude_uv","p2_mean_uv","gamma7090_roi_logratio"])
                    scorecols.append("nurovo_erp_gamma")
                    for label,response,baseline in [
                        ("n2_window", "n2_magnitude_uv", "n2_baseline_magnitude_uv"),
                        ("p2_window", "p2_mean_uv", "p2_baseline_mean_uv")]:
                        delta=d[response]-d[baseline]
                        sd=d[baseline].groupby(d.global_subject).transform("std").replace(0,np.nan)
                        d[label+"_delta"]=delta
                        d[label+"_z"]=delta/sd
                    sd=d.gamma7090_roi_baseline.groupby(d.global_subject).transform("std").replace(0,np.nan)
                    d["gamma_roi_z"]=d.gamma7090_roi_delta/sd
                    d["nurovo_erp_delta"]=grouped_score(d,["n2_window_delta","p2_window_delta"])
                    d["nurovo_erp_baseline_z"]=grouped_score(d,["n2_window_z","p2_window_z"])
                    d["nurovo_erp_gamma_baseline_z"]=grouped_score(d,["n2_window_z","p2_window_z","gamma_roi_z"])
                    scorecols += ["nurovo_erp_delta","nurovo_erp_baseline_z","nurovo_erp_gamma_baseline_z"]
                    previous=pd.read_csv(ROOT/"stage23_bsv86"/"scored_trials_1s.csv")
                    d=d.merge(previous[["global_subject","epoch","nurovo_ridge"]],on=["global_subject","epoch"],validate="one_to_one")
                    d=d.rename(columns={"nurovo_ridge":"nurovo_original14"})
                    scorecols=["nurovo_original14"]+scorecols
                    metrics+=GAMMA
                    native_scored=d
                score_rows.extend(summarize_scores(d,scorecols,cohort,condition))
                trends.append(trend_stats(d,metrics+scorecols,cohort,condition))
                for mintrials,label in [(8,"primary"),(4,"minimum4_sensitivity")]:
                    v,l=variance_table(d,metrics+scorecols,f"{cohort}:{condition}:{label}",boots=4999,minimum_trials=mintrials)
                    variance.append(v);levels.append(l)
                if cohort=="bsv86" and condition=="native_500hz":
                    adjusted,residual=adjust_order(d,metrics+scorecols)
                    for tag,values in [("order_adjusted",adjusted),("within_residual",residual)]:
                        frame=d[["global_subject","intensity_level"]].join(values)
                        v,l=variance_table(frame,metrics+scorecols,f"bsv86:{condition}:{tag}",boots=4999)
                        variance.append(v);levels.append(l)
                d.to_csv(OUT/f"{cohort}_{condition}_scored.csv",index=False)
                print(cohort,condition,"complete",flush=True)
        cols=["nurovo_original14","nurovo_common13","nurovo_erp_delta","nurovo_erp_baseline_z",
              "nurovo_erp_gamma_baseline_z","nurovo_erp","nurovo_erp_gamma"]
        ci,diff_ci=correlation_bootstrap(native_scored,cols)
        scores=pd.DataFrame(score_rows)
        scores=scores.merge(ci,on="score",how="left")
        # Bootstrap intervals above apply only to the native bsv86 rows.
        scores.loc[(scores.cohort!="bsv86") | (scores.condition!="native_500hz"),["correlation_ci_low","correlation_ci_high"]]=np.nan
        scores.to_csv(OUT/"score_comparison.csv",index=False)
        pd.concat(variance,ignore_index=True).to_csv(OUT/"variance_comparison.csv",index=False)
        pd.concat(levels,ignore_index=True).to_csv(OUT/"per_level_spread.csv",index=False)
        pd.concat(trends,ignore_index=True).to_csv(OUT/"mean_trends.csv",index=False)
        (OUT/"score_difference_ci.json").write_text(json.dumps({"comparison":"ERP+gamma minus original14 held-out correlation",
            "conditional_participant_bootstrap_ci":diff_ci.tolist(),"bootstrap_refits_models":False},indent=2),encoding="utf-8")
        make_plots(bsv,zhao,scores,native_scored)


if __name__=="__main__":
    main()
