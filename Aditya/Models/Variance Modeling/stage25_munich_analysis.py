"""Munich four-energy replication: held-out scores, means, variance, adaptation.

Original Stage 18 ridge is primary. Score families and feature families have
separate FDR correction within each analysis/session. Secondary analyses
are explicitly sensitivity checks, not independent confirmations.
"""
import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'stage25_munich'
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'.numba-cache'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mpl-cache'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

import stage23_bsv86_analysis as legacy
from stage1_baseline_normalization import base_feature_names

LEVELS = [1,2,3,4]
ENERGIES = np.array([2.5,3,3.5,4])
FOCUS = ['focused_n2','focused_p2','focused_gamma']


def audited_metadata():
    from stage25_munich_prepare import DATA,trial_table
    parts=[]
    for p in (OUT/'subjects').glob('*_metadata.csv'):
        stored=pd.read_csv(p)
        ident=p.name.replace('_metadata.csv','')
        fresh=trial_table(DATA/f'{ident}_task-varPain_eeg.vmrk')
        keys=['global_subject','session','laser_sample']
        qc=['peak_abs_uv','peak_to_peak_uv','qc_keep','qc_keep_100uv']
        fresh=fresh.merge(stored[keys+qc],on=keys,validate='one_to_one')
        if len(fresh)!=len(stored):raise ValueError('Metadata alignment loss')
        parts.append(fresh)
    result=pd.concat(parts,ignore_index=True)
    tables=sorted(DATA.glob('*/participants.tsv'))
    if not tables:raise ValueError('Missing released participants table')
    demo=pd.read_csv(tables[0],sep='\t')
    records=[]
    for session in [1,2]:
        record=pd.DataFrame({'global_subject':'munich_'+demo.participant_id.astype(str),
            'session':session,'recorded_age_years':pd.to_numeric(demo[f'age_ses{session}'],errors='coerce'),
            'recorded_sex':demo.sex.str.lower(),
            'baseline_handtemperature_c':pd.to_numeric(demo[f'handtemperature_ses{session}'],errors='coerce')})
        meds=demo[f'medication_ses{session}'].fillna('').str.strip()
        record['medication_entry']=meds
        record['medication_listed']=~meds.str.lower().isin(['','n/a','none','no','nein'])
        records.append(record)
    return result.merge(pd.concat(records),on=['global_subject','session'],validate='many_to_one')


def normalize_session(d):
    result = d.copy()
    person = result.global_subject.copy()
    result['global_subject'] = result.subject_session
    result = legacy.normalized(result)
    result['global_subject'] = person
    return result


def focused_scores(d):
    cols = [f+'_z' for f in FOCUS]
    predictions = np.zeros((len(d),3))
    for rep in range(3):
        for tr,te in GroupKFold(5,shuffle=True,random_state=23+rep).split(d,groups=d.global_subject):
            train = d.iloc[tr][cols]
            mu,sd = train.mean(),train.std().replace(0,1)
            xt=((train-mu)/sd).fillna(0)
            model=Ridge(alpha=1).fit(xt,d.iloc[tr].laser_energy_j)
            reference=model.predict(xt)
            pred=model.predict(((d.iloc[te][cols]-mu)/sd).fillna(0))
            predictions[te,rep]=50+10*(pred-reference.mean())/max(reference.std(ddof=1),1e-12)
    return predictions.mean(axis=1)


def order_adjust(d, cols):
    """Within-person-dose nuisance fit, evaluated at common mid-session timing.

    Fixed subject/dose means are removed only for estimating nuisance slopes.
    Both adjusted outcomes and full residuals are returned. No dose labels
    from held-out people enter score fitting; these are descriptive adjustments.
    """
    t=d.trial_fraction.to_numpy()-.5
    isi=d.previous_isi_s.fillna(d.previous_isi_s.median()).clip(0,30).to_numpy()
    prev=d.previous_intensity.fillna(2.5).to_numpy()-2.5
    z=np.column_stack([*(t*(d.intensity_level.to_numpy()==k) for k in LEVELS),
        *(t*t*(d.intensity_level.to_numpy()==k) for k in LEVELS),prev,(isi-np.median(isi))/10])
    groups=d.global_subject.astype(str)+'_'+d.intensity_level.astype(str)
    zn=pd.DataFrame(z,index=d.index)
    zr=zn-zn.groupby(groups).transform('mean')
    adjusted=d.copy()
    residual=d.copy()
    coefficients=[]
    for c in cols:
        y=d[c].replace([np.inf,-np.inf],np.nan)
        yr=y-y.groupby(groups).transform('mean')
        ok=yr.notna().to_numpy()
        if ok.sum()<30:
            continue
        beta=np.linalg.lstsq(zr.to_numpy()[ok],yr.to_numpy()[ok],rcond=None)[0]
        adjusted.loc[ok,c]=y.loc[ok]-z[ok]@beta
        residual.loc[ok,c]=yr.loc[ok]-zr.to_numpy()[ok]@beta
        coefficients.append(dict(metric=c,**{f'coefficient_{i}':b for i,b in enumerate(beta)}))
    return adjusted,residual,pd.DataFrame(coefficients)


def trend_tests(d,cols,label,boots):
    """Participant-paired four-dose trends; population dispersion uses bootstrap.

    Across-person variance of means contains sampling error, so also record
    an unbiased sampling-error subtraction (can legitimately be negative).
    """
    rows=[]
    rng=np.random.default_rng(2501)
    x=ENERGIES-ENERGIES.mean()
    for c in cols:
        g=d.groupby(['global_subject','intensity_level'])[c].agg(['mean','var','count'])
        m=g['mean'].unstack().reindex(columns=LEVELS)
        v=g['var'].unstack().reindex(columns=LEVELS)
        n=g['count'].unstack().reindex(columns=LEVELS)
        ok=m.notna().all(axis=1)&(n>=8).all(axis=1)&(v>0).all(axis=1)
        a,w,cnt=m.loc[ok].to_numpy(),v.loc[ok].to_numpy(),n.loc[ok].to_numpy()
        if len(a)<10: continue
        meanslopes=a@x/(x@x)
        quadratic=x*x-np.mean(x*x)
        quadratic_slopes=a@quadratic/(quadratic@quadratic)
        varslopes=np.log(w)@x/(x@x)
        # Independent across-person spreads at each dose; resample paired people.
        bidx=rng.integers(0,len(a),size=(boots,len(a)))
        bv=np.var(a[bidx],axis=1,ddof=1)
        bslopes=np.log(np.maximum(bv,1e-30))@x/(x@x)
        observed=a.var(axis=0,ddof=1)
        corrected=observed-np.mean(w/cnt,axis=0)
        rows.append(dict(analysis=label,metric=c,n_subjects=len(a),
            mean_slope_per_j=meanslopes.mean(),mean_slope_p=stats.ttest_1samp(meanslopes,0).pvalue,
            mean_quadratic_coefficient=quadratic_slopes.mean(),mean_quadratic_p=stats.ttest_1samp(quadratic_slopes,0).pvalue,
            within_logvariance_slope_per_j=varslopes.mean(),within_trend_p=stats.ttest_1samp(varslopes,0).pvalue,
            between_logvariance_slope_per_j=np.log(observed)@x/(x@x),
            between_slope_ci_low=np.quantile(bslopes,.025),between_slope_ci_high=np.quantile(bslopes,.975),
            corrected_between_var_low=corrected[0],corrected_between_var_high=corrected[-1],
            corrected_between_ratio=corrected[-1]/corrected[0] if corrected[0]>0 and corrected[-1]>0 else np.nan))
    result=pd.DataFrame(rows)
    for p in ['mean_slope_p','mean_quadratic_p','within_trend_p']:
        result[p[:-2]+'_q']=np.nan
        score=result.metric.str.contains('ridge|nurovo')
        for mask in [score,~score]:
            valid=mask&result[p].notna()
            if valid.any(): result.loc[valid,p[:-2]+'_q']=multipletests(result.loc[valid,p],method='fdr_bh')[1]
    return result


def adaptation_variance(d,cols,label):
    """Paired early/late variance changes at the SAME energy, within a session."""
    rows=[]
    for c in cols:
        for level,p in d.groupby('intensity_level'):
            g=p.groupby(['global_subject','half'])[c].agg(['var','count'])
            v=g['var'].unstack().reindex(columns=['early','late'])
            n=g['count'].unstack().reindex(columns=['early','late'])
            ok=(n>=4).all(axis=1)&(v>0).all(axis=1)&v.notna().all(axis=1)
            if ok.sum()<10:continue
            ratios=np.log(v.loc[ok,'late']/v.loc[ok,'early'])
            interval=stats.t.interval(.95,len(ratios)-1,loc=ratios.mean(),scale=stats.sem(ratios))
            rows.append(dict(analysis=label,metric=c,intensity_level=level,n_subjects=int(ok.sum()),
                late_early_variance_ratio=np.exp(ratios.mean()),ci_low=np.exp(interval[0]),
                ci_high=np.exp(interval[1]),p=stats.ttest_1samp(ratios,0).pvalue))
    result=pd.DataFrame(rows)
    result['q']=np.nan
    score=result.metric.str.contains('ridge|nurovo')
    behavior=result.metric.eq('rating')
    for mask in [score,behavior,~score&~behavior]:
        valid=mask&result.p.notna()
        if valid.any():result.loc[valid,'q']=multipletests(result.loc[valid,'p'],method='fdr_bh')[1]
    return result


def demographic_adjust(d,cols):
    """Exploratory removal of dose-specific age/sex associations in person means."""
    available=d.recorded_age_years.notna()&d.recorded_sex.isin(['f','m'])
    original=d.loc[available].copy()
    adjusted=original.copy()
    for level,p in original.groupby('intensity_level'):
        means=p.groupby('global_subject')[cols].mean()
        info=p.groupby('global_subject')[['recorded_age_years','recorded_sex']].first().loc[means.index]
        age=(info.recorded_age_years.to_numpy()-40)/20
        cov=np.column_stack([age,age*age,(info.recorded_sex=='f').to_numpy(float)])
        cov-=cov.mean(axis=0)
        design=np.c_[np.ones(len(cov)),cov]
        for c in cols:
            valid=means[c].notna().to_numpy()
            if valid.sum()<10:continue
            beta=np.linalg.lstsq(design[valid],means.loc[valid,c],rcond=None)[0]
            effect=pd.Series(cov@beta[1:],index=means.index)
            rows=adjusted.intensity_level==level
            adjusted.loc[rows,c]-=adjusted.loc[rows,'global_subject'].map(effect).to_numpy()
    return original,adjusted


def mean_models(d, cols, label):
    """Participant random intercept/slopes in the historical Stage 4 format."""
    import statsmodels.formula.api as smf
    from stage23_bsv86_models import fit_mixed
    rows=[]
    for c in cols:
        part=d[['global_subject','laser_energy_j',c]].replace([np.inf,-np.inf],np.nan).dropna()
        sd=part[c].std()
        if not np.isfinite(sd) or sd==0: continue
        part=part.rename(columns={c:'outcome'})
        part['outcome']=(part.outcome-part.outcome.mean())/sd
        part['energy']=part.laser_energy_j-3.25
        try:
            linear=fit_mixed(smf.mixedlm('outcome ~ energy',part,groups=part.global_subject,re_formula='1'))
            quadratic=fit_mixed(smf.mixedlm('outcome ~ energy + I(energy**2)',part,groups=part.global_subject,re_formula='1'))
            slope=fit_mixed(smf.mixedlm('outcome ~ energy',part,groups=part.global_subject,re_formula='~energy'))
            row=dict(analysis=label,metric=c,linear_beta=linear.params['energy'],linear_p=linear.pvalues['energy'],
                quadratic_beta=quadratic.params['I(energy ** 2)'],quadratic_p=quadratic.pvalues['I(energy ** 2)'],
                random_slope_lr=max(0,2*(slope.llf-linear.llf)),random_slope_variance=slope.cov_re.iloc[1,1],
                residual_variance=slope.scale,converged=bool(linear.converged and quadratic.converged and slope.converged))
            # Boundary null makes ordinary chi-square a rough descriptive reference only.
            row['random_slope_p_approx']=stats.chi2.sf(row['random_slope_lr'],2)
        except Exception as exc:
            row=dict(analysis=label,metric=c,error=str(exc))
        rows.append(row)
    return pd.DataFrame(rows)


def analyze(window,boots):
    pattern='sub-*_ses-*_features_1s.csv' if window=='1s' else 'sub-*_ses-*_600ms_features_600ms.csv'
    files=sorted((OUT/'subjects').glob(pattern))
    raw=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    # Refresh metadata separately from expensive feature caches: original marker
    # comments and aborted/restarted commands remain auditable after parser fixes.
    fresh=audited_metadata()
    keys=['global_subject','session','laser_sample']
    expected_rows=len(raw)
    raw=raw.drop(columns=[c for c in fresh if c in raw and c not in keys]).merge(fresh,on=keys,validate='one_to_one')
    if len(raw)!=expected_rows or len(raw)!=len(fresh):
        raise ValueError(f'Incomplete feature/metadata alignment: {len(raw)}/{expected_rows}/{len(fresh)}')
    if raw.duplicated(['global_subject','session','epoch']).any(): raise ValueError('Duplicate trials')
    raw.to_csv(OUT/f'features_combined_{window}.csv',index=False)
    features=base_feature_names(raw.columns)
    primary=normalize_session(raw[raw.qc_keep].reset_index(drop=True))
    sc,cv,weights=legacy.scores(primary,[f for f in features if f not in FOCUS])
    d=pd.concat([primary,sc],axis=1)
    if window=='1s': d['nurovo_focused_ridge']=focused_scores(d)
    scores=[c for c in d if c in sc and not c.endswith('_fold_sd')]
    if window=='1s': scores+=['nurovo_focused_ridge']
    d.to_csv(OUT/f'scored_trials_{window}.csv',index=False)
    cv.to_csv(OUT/f'score_cv_{window}.csv',index=False)
    weights.to_csv(OUT/f'score_fold_weights_{window}.csv',index=False)
    cols=[f+'_z' for f in features if f!='riemann_dist_from_mean']+scores
    counts=d.groupby(['global_subject','session','intensity_level']).size().unstack('intensity_level').reindex(columns=LEVELS)
    eligible=(counts>=8).all(axis=1).unstack('session').reindex(columns=[1,2]).fillna(False)
    paired_people=eligible.index[eligible.all(axis=1)]
    eligible.to_csv(OUT/f'paired_session_eligibility_{window}.csv')
    tables,levels,trends,habits,corrs,adapt=[],[],[],[],[],[]
    def variance(frame,chosen,label,minimum=8):
        if frame.global_subject.nunique()<10: return
        a,b=legacy.variance_table(frame,chosen,label,boots,minimum,level_values=LEVELS)
        tables.append(a); levels.append(b)
    for session,part in d.groupby('session'):
        part=part.reset_index(drop=True)
        label=f'session{session}'
        variance(part,cols,label+'_primary_z')
        variance(part[part.global_subject.isin(paired_people)],cols,label+'_paired_sessions')
        trends.append(trend_tests(part,cols,label+'_primary_z',boots))
        variance(part,[f+'_delta_abs' for f in features if f!='riemann_dist_from_mean'],label+'_raw_delta')
        variance(part,[f+'_baseline' for f in features if f!='riemann_dist_from_mean'],label+'_baseline_control')
        variance(part,[f+'_response' for f in features if f!='riemann_dist_from_mean'],label+'_raw_response')
        adjusted,residual,coef=order_adjust(part,cols)
        coef.to_csv(OUT/f'order_coefficients_{label}_{window}.csv',index=False)
        variance(adjusted,cols,label+'_order_adjusted')
        variance(residual,cols,label+'_within_residual')
        complete,demographic=demographic_adjust(part,cols)
        variance(complete,cols,label+'_demographic_complete_case')
        variance(demographic,cols,label+'_age_sex_adjusted')
        for suffix,subset in [('strict_100uv',part[part.qc_keep_100uv]),
            ('early_half',part[part.trial_order<=40]),('late_half',part[part.trial_order>40]),
            ('exclude_first10',part[part.trial_order>10]),('exclude_restarts',part[part.restart_count==0]),
            ('no_medication_listed',part[~part.medication_listed])]:
            variance(subset,cols,label+'_'+suffix,4 if 'half' in suffix else 8)
        h=legacy.habituation(part,cols+['rating']); h['analysis']=label
        is_score=h.metric.isin(scores);is_rating=h.metric.eq('rating')
        for mask in [is_score,is_rating,~is_score&~is_rating]:
            valid=mask&h.p.notna()
            if valid.any():h.loc[valid,'q']=multipletests(h.loc[valid,'p'],method='fdr_bh')[1]
        habits.append(h)
        adapt.append(adaptation_variance(part,cols+['rating'],label))
        c=legacy.correlations(part,scores);c['analysis']=label;corrs.append(c)
        # Dedicated common-reference holdout checks fold-dependent score scaling.
        people=np.array(sorted(part.global_subject.unique()))
        np.random.default_rng(25).shuffle(people)
        train=part.global_subject.isin(people[:len(people)//2])
        fcols=[f+'_z' for f in legacy.REVIEW]
        mu,sd=part.loc[train,fcols].mean(),part.loc[train,fcols].std().replace(0,1)
        xt=((part.loc[train,fcols]-mu)/sd).fillna(0)
        model=Ridge(alpha=1).fit(xt,part.loc[train,'laser_energy_j'])
        ref=model.predict(xt)
        hold=part.loc[~train].copy()
        hold['nurovo_ridge']=50+10*(model.predict(((hold[fcols]-mu)/sd).fillna(0))-ref.mean())/ref.std(ddof=1)
        variance(hold,['nurovo_ridge'],label+'_common_reference_holdout')
        if window=='1s':
            picked=['std_z','n2p2_amplitude_z','gamma_cz_z','delta_power_abs_z']+scores
            mean_models(part,picked,label).to_csv(OUT/f'mean_random_slope_models_{label}.csv',index=False)
    # No-amplitude-rejection sensitivity requires independently refitting scores.
    all_d=normalize_session(raw.reset_index(drop=True))
    all_sc,_,_=legacy.scores(all_d,[f for f in features if f not in FOCUS],repeats=1)
    all_d=pd.concat([all_d,all_sc],axis=1)
    for session,part in all_d.groupby('session'):
        variance(part,[c for c in cols if c in part],f'session{session}_no_amplitude_rejection')
    var=pd.concat(tables,ignore_index=True)
    lev=pd.concat(levels,ignore_index=True)
    var.to_csv(OUT/f'variance_tests_{window}.csv',index=False)
    lev.to_csv(OUT/f'per_level_spread_{window}.csv',index=False)
    pd.concat(trends).to_csv(OUT/f'four_dose_trends_{window}.csv',index=False)
    pd.concat(habits).to_csv(OUT/f'habituation_{window}.csv',index=False)
    pd.concat(adapt).to_csv(OUT/f'adaptation_variance_{window}.csv',index=False)
    pd.concat(corrs).to_csv(OUT/f'score_correlations_{window}.csv',index=False)
    raw.groupby(['session','intensity_level']).agg(n=('epoch','size'),retained=('qc_keep','sum'),strict_retained=('qc_keep_100uv','sum')).to_csv(OUT/'retention_by_energy.csv')
    # Same person paired across sessions; summarize agreement without adding people.
    if window=='1s':
        rows=[]
        for c in scores+['rating','std_z','n2p2_amplitude_z','gamma_cz_z']:
            g=d.groupby(['global_subject','session','intensity_level'])[c].mean().unstack('session')
            for level,p in g.groupby('intensity_level'):
                p=p.dropna()
                if len(p)>10 and 1 in p and 2 in p:
                    rows.append(dict(metric=c,intensity_level=level,n_people=len(p),
                        session_correlation=stats.pearsonr(p[1],p[2]).statistic,
                        session2_minus_session1=(p[2]-p[1]).mean()))
        pd.DataFrame(rows).to_csv(OUT/'session_agreement.csv',index=False)
    return d,var,lev


def plots(d,var,lev):
    colors={'nurovo_ridge':'#2a78d6','expanded_ridge':'#eb6834','nurovo_focused_ridge':'#38866b'}
    labels={'nurovo_ridge':'Original Nurovo','expanded_ridge':'Expanded feature score',
            'nurovo_focused_ridge':'Focused ERP/gamma score'}
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for row,session in enumerate([1,2]):
        for score,color in colors.items():
            g=lev[(lev.analysis==f'session{session}_primary_z')&(lev.metric==score)]
            for j,y in enumerate(['subject_mean','between_sd','within_geomean_sd']):
                axes[row,j].plot(ENERGIES,g[y],'o-',color=color,label=labels[score])
        for ax,title in zip(axes[row],['Mean score','Across-person SD of dose means','Geometric mean within-person trial SD']):
            ax.set(title=f'Session {session}: {title}',xlabel='Laser pulse energy (J)',xticks=ENERGIES)
            ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(OUT/f'score_intensity_spread.{ext}',dpi=180)
    plt.close(fig)
    selected=['std_z','variance_z','delta_power_abs_z','theta_power_abs_z','alpha_power_abs_z',
              'beta_power_abs_z','gamma_power_abs_z','n2p2_amplitude_z','gamma_cz_z',
              'review_spectral_entropy_z','sample_entropy_z','higuchi_fd_z']
    fig,axes=plt.subplots(2,2,figsize=(14,10))
    for row,session in enumerate([1,2]):
        p=var[(var.analysis==f'session{session}_primary_z')&var.metric.isin(selected)].set_index('metric').reindex(selected).dropna(subset=['between_var_ratio_high_low'])
        for col,prefix,title in [(0,'between','Across-person variance'),(1,'within','Within-person trial variance')]:
            ratio=p.between_var_ratio_high_low if prefix=='between' else p.within_geomean_var_ratio
            lo=p.between_ratio_ci_low if prefix=='between' else p.within_ratio_ci_low
            hi=p.between_ratio_ci_high if prefix=='between' else p.within_ratio_ci_high
            ax=axes[row,col]
            ax.errorbar(ratio,np.arange(len(p)),xerr=np.maximum(0,np.array([ratio-lo,hi-ratio])),fmt='o',color='#2a78d6')
            ax.set_yticks(np.arange(len(p)),p.index)
            ax.axvline(1,color='gray',ls='--')
            ax.set(xscale='log',xlabel='4.0 / 2.5 J variance ratio (95% participant-bootstrap CI)',
                title=f'Session {session}: {title}')
            ax.grid(axis='x',alpha=.2)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(OUT/f'feature_variance_ratios.{ext}',dpi=180)
    plt.close(fig)
    for metric,label in [('std_delta_abs','Cz standard deviation change (uV)'),
                         ('n2p2_amplitude_delta_abs','N2-P2 amplitude change (uV)'),
                         ('gamma_cz_delta_abs','Cz 30-80 Hz log-power change')]:
        fig,axes=plt.subplots(2,2,figsize=(13,8))
        for row,session in enumerate([1,2]):
            p=d[d.session==session]
            group=p.groupby(['global_subject','laser_energy_j'])[metric].agg(['mean','count'])
            means=group['mean'].unstack().reindex(columns=ENERGIES)
            counts=group['count'].unstack().reindex(columns=ENERGIES)
            eligible=(counts>=8).all(axis=1)&means.notna().all(axis=1)
            means=means.loc[eligible]
            p=p[p.global_subject.isin(means.index)]
            axes[row,0].scatter(p.laser_energy_j,p[metric],s=3,alpha=.08,color='#898781',rasterized=True)
            axes[row,0].errorbar(ENERGIES,means.mean(),yerr=means.sem(),fmt='o',color='#2a78d6',label='Mean +/- SE across people')
            xx=np.linspace(2.5,4,100)
            for degree,color,style in [(1,'#2a78d6','-'),(2,'#eb6834','--')]:
                yy=np.polyval(np.polyfit(ENERGIES,means.mean(),degree),xx)
                axes[row,0].plot(xx,yy,color=color,ls=style,label=('Linear' if degree==1 else 'Quadratic')+' guide')
            axes[row,1].plot(ENERGIES,means.to_numpy().T,color='#898781',alpha=.15,lw=.6)
            axes[row,1].plot(ENERGIES,means.mean(),'o-',color='#2a78d6',lw=2.5)
            for ax in axes[row]:
                ax.set(xlabel='Laser pulse energy (J)',ylabel=label,title=f'Session {session} ({len(means)} people)',xticks=ENERGIES)
                ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
        axes[0,0].legend(fontsize=8);fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(OUT/f'{metric}_by_energy.{ext}',dpi=180)
        plt.close(fig)
    assignments=d.groupby(['global_subject','laser_energy_j']).size().unstack().reindex(columns=ENERGIES)
    fig,ax=plt.subplots(figsize=(13,4))
    for energy in ENERGIES:
        present=assignments[energy].notna().to_numpy()
        ax.plot(np.arange(1,len(assignments)+1)[present],np.full(present.sum(),energy),'.',ms=3,label=f'{energy:.1f} J')
    ax.set(xlabel='Participant index',ylabel='Laser pulse energy (J)',yticks=ENERGIES,
        title='Shared physical energy levels across participants (retained trial data)')
    ax.grid(alpha=.2);ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.17))
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(OUT/f'laser_energy_per_person.{ext}',dpi=180)
    plt.close(fig)


def report(d,var):
    correlations=pd.read_csv(OUT/'score_correlations_1s.csv')
    habits=pd.read_csv(OUT/'habituation_1s.csv')
    summary={'n_people':int(d.global_subject.nunique()),'n_sessions':int(d.subject_session.nunique()),
             'n_primary_trials':len(d),'primary':[], 'source':'https://osf.io/z2h86/'}
    for session in [1,2]:
        row=var[(var.analysis==f'session{session}_primary_z')&(var.metric=='nurovo_ridge')].iloc[0].to_dict()
        f=var[(var.analysis==f'session{session}_primary_z')&var.metric.str.endswith('_z')]
        row['features_between_increasing_q05']=int(((f.between_dispersion_q<.05)&(f.between_var_ratio_high_low>1)).sum())
        row['features_within_increasing_q05']=int(((f.within_variance_q<.05)&(f.within_geomean_var_ratio>1)).sum())
        c=correlations[(correlations.analysis==f'session{session}')&(correlations.metric=='nurovo_ridge')]
        row['heldout_intensity_r']=float(c[c.target=='intensity_level'].pearson_r.iloc[0])
        row['heldout_rating_r']=float(c[c.target=='rating'].pearson_r.iloc[0])
        h=habits[(habits.analysis==f'session{session}')&(habits.metric=='nurovo_ridge')]
        row['dose_levels_with_declining_score_q05']=int(((h.q<.05)&(h.mean_session_slope<0)).sum())
        row['session']=session;summary['primary'].append(row)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    lines=['MUNICH DATASET AND RESULTS','',
        'Question: does increasing laser pulse energy increase EEG-feature or Nurovo-score variance?',
        '',f'Processed cohort: {summary["n_people"]} people, {summary["n_sessions"]} sessions, {len(d)} retained trials.',
        'Doses are fixed across participants: 2.5, 3.0, 3.5 and 4.0 J. Joules describe pulse energy.',
        'Identical energy does not imply identical pain. See rating_summary_by_energy.csv, including zero ratings.',
        'Source: https://osf.io/z2h86/ ; paper: https://doi.org/10.1371/journal.pbio.3003948',
        '', 'RESULTS OF OUR REANALYSIS (not values copied from the paper)']
    for row in summary['primary']:
        lines += ['',f'Session {row["session"]}: primary Stage 18 ridge score',
            f'  Eligible participants with at least 8 retained trials at every dose: {row["n_subjects"]}.',
            f'  Across-person high/low variance ratio: {row["between_var_ratio_high_low"]:.3f} '
            f'(95% CI {row["between_ratio_ci_low"]:.3f}-{row["between_ratio_ci_high"]:.3f}; paired dispersion q={row["between_dispersion_q"]:.4g}).',
            f'  Within-person high/low variance ratio: {row["within_geomean_var_ratio"]:.3f} '
            f'(95% CI {row["within_ratio_ci_low"]:.3f}-{row["within_ratio_ci_high"]:.3f}; q={row["within_variance_q"]:.4g}).',
            '  Ratios above 1 mean more variation at 4.0 J than at 2.5 J; below 1 mean less.',
            f'  Variance of participant means increased at every dose: {row["between_monotonic"]}.',
            f'  Held-out score correlation: dose r={row["heldout_intensity_r"]:.3f}; pain-rating r={row["heldout_rating_r"]:.3f}.',
            f'  Energy levels with a declining score over trial order at q<0.05: {row["dose_levels_with_declining_score_q05"]}/4.',
            f'  Normalized EEG features with high>low dispersion/variance and q<0.05: '
            f'{row["features_between_increasing_q05"]} across people; {row["features_within_increasing_q05"]} within people.']
        adjusted=var[(var.analysis==f'session{row["session"]}_order_adjusted')&(var.metric=='nurovo_ridge')].iloc[0]
        lines += [f'  After trial-order adjustment: across-person ratio {adjusted.between_var_ratio_high_low:.3f}; '
                  f'within-person ratio {adjusted.within_geomean_var_ratio:.3f}.']
    lines += ['', 'HOW TO READ THESE RESULTS',
        'Across-person variation measures dispersion of each person\'s mean at a given dose.',
        'Within-person variation measures trial-to-trial variability within a person at that dose.',
        'The latter ratio is a geometric mean of paired individual variance ratios. These are different questions.',
        'Confidence intervals resample whole participants, preserving all four doses.',
        'The bootstrap treats fitted held-out scores as fixed; it does not refit models in each resample.',
        'FDR q values adjust',
        'for multiple tests within the score family or feature family separately. High/low contrasts alone',
        'do not establish a monotonic four-dose relationship; see four_dose_trends_1s.csv.',
        '', 'PROCESSING AND SCORE',
        'Raw acquisition is 1,000 Hz with a 250 Hz low-pass. We filter continuous EEG at 0.5-120 Hz,',
        'notch 50 Hz, resample to 500 Hz, interpolate label-blind bad channels, restore FCz and average-reference.',
        'ICA uses 25 components and conservative Fp1/Fp2 ocular proxies because there are no recorded EOG channels.',
        'Epochs are aligned to actual Laser markers, with -1 to 0 s baseline and 0 to 1 s response.',
        'Primary artifact rejection is +/-150 uV across scalp channels; +/-100 uV and no-rejection checks are provided.',
        'Features and baseline normalization follow the original repository. Normalization is within person AND session.',
        'Gamma is available, although high-frequency scalp EEG remains susceptible to muscle contamination.',
        'A one-second window provides limited resolution for delta; delta effects can include evoked waveforms.',
        'Scores use participant-separated five-fold validation repeated three times. Both sessions of a person',
        'always stay together. Feature scaling and score weights use training participants only. Test-person',
        'normalization uses their batch of unlabeled baseline windows. Scores are 50 + 10 training-reference SDs,',
        'not clinical 0-100 pain ratings. The focused ERP/gamma score is secondary.',
        '', 'HABITUATION AND ROBUSTNESS',
        'The design interleaves doses within blocks, moves the laser site, jitters intervals, and includes a break.',
        'It also has familiarization pulses. These methods do not establish absence of adaptation.',
        'habituation_1s.csv reports dose-specific trial-order trends. variance_tests_1s.csv includes',
        'adaptation_variance_1s.csv tests early/late variance changes at the same physical energy.',
        'order-adjusted, early/late, strict-QC, baseline-control, raw-scale and common-reference holdout checks.',
        'A separate sensitivity check excludes recordings with restarted experiment markers.',
        'Other exploratory checks remove dose-specific age/sex associations or restrict to sessions with no',
        'medication listed in the released table. A blank medication entry does not verify absence of medication.',
        'Four-dose trend tables include a sampling-error subtraction for variance of participant means.',
        'Results should be interpreted across these checks and both sessions, not by a single favorable p value.',
        'The 600 ms analysis is a window-length sensitivity check. Sessions are not treated as independent people.',
        '', 'DATA AUDIT',
        'The repository README lists 3.4 J once; its event dictionary explicitly maps S3 to 3.5 J, agreeing with',
        'the paper. We use the event dictionary. Missing laser pulses and missing/ambiguous ratings are audited;',
        'The public inventory contains 327 pain recordings from 165 people (165 first visits and 162 second visits).',
        'Participant 077 has no released pain recording, although the README only flags their second visit.',
        'a missing rating does not discard otherwise usable EEG. Our cohort/QC can differ from the paper\'s 161.',
        'See processing_status.json, subject logs/QC files, retention_by_energy.csv and trial_audit.csv.',
        '', 'FILES',
        'score_intensity_spread.png: score means and both kinds of spread, separately by session.',
        'feature_variance_ratios.png: high/low variance ratios for a predefined selection of EEG features.',
        '*_by_energy.png: feature trial scatter and individual participant curves.',
        'variance_tests_1s.csv: primary ratios and sensitivity checks.',
        'four_dose_trends_1s.csv: dose-trend tests, not just endpoint contrasts.',
        'scored_trials_1s.csv: retained trial data and held-out scores.',
        'score_correlations_1s.csv: score relationships to dose and subjective ratings.',
        'session_agreement.csv: agreement between recordings from the same people.',
        'mean_random_slope_models_session*.csv: historical mixed-model mean/individual-slope follow-up.',
        '', 'The previous bsv86 raw download was removed as requested. Its results/scripts and small provenance',
        'files were preserved under stage23_bsv86. This analysis does not overwrite the old Zhao demo.']
    (OUT/'dataset_and_results_explained.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--watch',action='store_true')
    ap.add_argument('--boots',type=int,default=4999)
    args=ap.parse_args()
    while not (OUT/'processing_status.json').exists():
        if not args.watch:raise SystemExit('Run preparation first')
        time.sleep(10)
    if args.watch:
        # Re-import the final source after a long download, rather than keeping
        # an earlier in-memory version of analysis functions for several hours.
        import subprocess,sys
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--boots',str(args.boots)],check=True)
        return
    status=json.loads((OUT/'processing_status.json').read_text())
    if status['failed']:raise SystemExit(f'Unresolved processing failures: {status["failed"]}')
    metadata=audited_metadata()
    metadata.groupby(['global_subject','session']).agg(n_lasers=('epoch','size'),
        missing_ratings=('rating',lambda x:int(x.isna().sum())),
        ambiguous_ratings=('rating_ambiguous','sum'),commands=('recorded_commands','first'),
        invalid_ratings=('rating_out_of_range','sum'),restart_count=('restart_count','first'),
        commands_without_laser=('missing_laser_commands','first'),
        min_isi_s=('previous_isi_s','min'),median_isi_s=('previous_isi_s','median'),
        max_isi_s=('previous_isi_s','max'),n_qc=('qc_keep','sum')).to_csv(OUT/'trial_audit.csv')
    metadata.groupby(['session','intensity_level','block']).size().to_csv(OUT/'dose_order_balance.csv',header=['n'])
    metadata.groupby(['session','laser_energy_j']).rating.agg(['count','mean','median','std',
        lambda x:float((x.dropna()==0).mean())]).rename(columns={'<lambda_0>':'fraction_zero_ratings'}).to_csv(OUT/'rating_summary_by_energy.csv')
    with threadpool_limits(limits=2):
        d,var,lev=analyze('1s',args.boots)
        analyze('600ms',min(args.boots,1999))
        plots(d,var,lev);report(d,var)
    manifest=json.loads((ROOT/'data_munich'/'inventory.json').read_text())
    pd.DataFrame([dict(name=r['attributes']['name'],bytes=r['attributes']['size'],
        component=r['component'],sha256=r['attributes'].get('extra',{}).get('hashes',{}).get('sha256'),
        download_url=r['links'].get('download')) for r in manifest
        if 'task-varPain' in r['attributes']['name']]).to_csv(OUT/'download_manifest.csv',index=False)
    # Keep the user's original plain-text entry point current after completion.
    import shutil
    shutil.copyfile(OUT/'dataset_and_results_explained.txt',ROOT/'dataset_and_results_explained.txt')
    (OUT/'analysis_complete.json').write_text(json.dumps({'time':time.time(),'bootstrap_samples':args.boots},indent=2))


if __name__=='__main__':main()
