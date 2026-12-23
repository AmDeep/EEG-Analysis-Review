"""Stage 45. Can a scalp reference track prestimulus central EEG and spare the response?"""
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

import stage43_waveform as stage43

OUT = Path("stage45_reference")
CENTRAL = ["C3","Cz","C4"]
CHANNELS = "Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 CP5 CP1 CP2 CP6 P7 P3 Pz P4 P8 O1 Oz O2".split()
ID = stage43.ID
PATHS = {"Zhao":"nurovo_epochs_baseline_all.npz","Tiemann":"stage23_bsv86/epochs_all.npz"}


def stream(path, frame):
    """Read contiguous participants from a trusted local epoch archive."""
    with np.load(path,allow_pickle=True) as z:
        fs = int(z["sfreq"].item())
        channels = z["ch_names"].tolist()
        who,epoch,power = z[ID].astype(str),z["epoch"],z["power"]
        assert z["tmin"].item()==-1 and fs in (250,500)
    bounds = np.r_[0,1+np.flatnonzero(who[1:]!=who[:-1]),len(who)]
    assert len(bounds)==len(set(who))+1
    lookup = frame.groupby(ID).indices
    with zipfile.ZipFile(path).open("X.npy") as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,order,dtype = np.lib.format.read_array_header_1_0(f)
        assert shape==(len(who),len(channels),2*fs) and not order
        for a,b in zip(bounds[:-1],bounds[1:]):
            x=np.frombuffer(f.read(int((b-a)*shape[1]*shape[2]*dtype.itemsize)),dtype).reshape(-1,*shape[1:])
            person=who[a]
            if person not in lookup:
                continue
            ix=lookup[person]
            sel=pd.Index(epoch[a:b]).get_indexer(frame.epoch.values[ix])
            assert (sel>=0).all()
            np.testing.assert_allclose(power[a:b][sel],frame[stage43.base.DOSE].values[ix])
            x=x[sel][:,[channels.index(c) for c in CHANNELS]].astype(float)
            sos=butter(2,[1,30],btype="bandpass",fs=fs,output="sos")
            yield person,ix,sosfiltfilt(sos,x,axis=-1)[:,:,::fs//250]


def center(x):
    return x-x.mean(-1,keepdims=True)


def corr(x,y):
    x,y=center(x),center(y)
    return (x*y).mean(-1)/(x.std(-1)*y.std(-1)).clip(min=1e-12)


def windows(x):
    # 500 ms each, deliberately separated from onset.
    return x[:,:,75:200],x[:,:,275:400]


def screen(x):
    pre,post=windows(x)
    a,b=pre.std(-1),post.std(-1)
    trial_change=np.log(b/a)
    # Off-diagonal dot products estimate time-locked power without averaging noise bias.
    def energy(v):
        v=center(v)/a.mean(0)[None,:,None]
        return ((v.sum(0)**2-(v*v).sum(0)).mean(-1))/(len(v)*(len(v)-1))
    data={"log_change":np.median(trial_change,axis=0),"evoked":energy(post),"placebo":energy(pre)}
    for target in CENTRAL:
        j=CHANNELS.index(target)
        data[target+"_corr"]=np.median(corr(pre,pre[:,j:j+1]),axis=0)
        data[target+"_scale_corr"]=corr(np.log(a.T),np.log(a.T[j:j+1]))
    return data


def direction(x,r,i,j):
    """Compare direction from SD and N2-P2 voltage at a target, across reference choices."""
    sd=x[:,:,250:].std(-1)
    amp=x[:,:,325:387].max(-1)-x[:,:,287:337].min(-1)
    def score(v):
        return ((1+np.sign(v[j]-v[i])*np.sign(r[j]-r[i])[:,None])/2).mean(0)
    return score(sd),score(amp)


def utility(x,r,i,j,target):
    pre,post=windows(x)
    t=CHANNELS.index(target)
    y=x[:,t:t+1]
    a=center(pre)
    # Fit on the prestimulus window of each event. Never fit on post-event data.
    gain=(a*a[:,t:t+1]).sum(-1)/(a*a).sum(-1).clip(min=1e-12)
    gain=gain.clip(-2,2)
    choices={"original":y,"subtract":y-x,"scaled":y-gain[:,:,None]*x}
    out=[]
    for mode,signal in choices.items():
        before,after=windows(signal)
        sd,amp=direction(signal,r,i,j)
        for k,site in enumerate(["none"] if mode=="original" else CHANNELS):
            if site==target:
                continue
            out.append(dict(target=target,site=site,mode=mode,sd=sd[k],amp=amp[k],
                pre_sd=np.median(before[:,k].std(-1)/pre[:,t].std(-1)),
                post_sd=np.median(after[:,k].std(-1)/post[:,t].std(-1))))
    return out


def aggregate(stats,cohort,montage):
    arrays={key:np.stack([v[key] for v in stats]) for key in stats[0]}
    n=len(stats)
    rng=np.random.default_rng(45)
    weights=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=2000)])/n
    means={k:weights@v for k,v in arrays.items()}
    change=100*np.expm1(means["log_change"])
    out=[]
    for target in CENTRAL:
        t=CHANNELS.index(target)
        wave=means[target+"_corr"]
        response=np.sqrt(means["evoked"].clip(min=0)/means["evoked"][:,t:t+1].clip(min=1e-12))
        for k,site in enumerate(CHANNELS):
            row=dict(cohort=cohort,montage=montage,people=n,target=target,site=site,
                     scale_corr=means[target+"_scale_corr"][0,k],
                     pre_energy=means["placebo"][0,k],post_energy=means["evoked"][0,k],
                     individual_match=np.mean((arrays[target+"_corr"][:,k]>=.6)&
                                              (abs(np.expm1(arrays["log_change"][:,k]))<=.05)))
            for name,vals in [("corr",wave),("sd_pct",change),("evoked_ratio",response)]:
                lo,hi=np.percentile(vals[1:,k],[2.5,97.5])
                row.update({name:vals[0,k],name+"_lo":lo,name+"_hi":hi})
            out.append(row)
    return out


def summarize_utility(rows):
    data=pd.DataFrame(rows)
    out=[]
    for (cohort,target),g in data.groupby(["cohort","target"]):
        ref=g[g["mode"]=="original"].set_index("person")
        weights=np.random.default_rng(46).multinomial(len(ref),np.full(len(ref),1/len(ref)),size=3000)/len(ref)
        for (mode,site),v in g.groupby(["mode","site"]):
            p=v.set_index("person").loc[ref.index]
            row=dict(cohort=cohort,target=target,mode=mode,site=site,people=len(p),
                     pairs=p.pairs.sum(),pre_sd=p.pre_sd.mean(),post_sd=p.post_sd.mean())
            for metric in ["sd","amp"]:
                delta=(p[metric]-ref[metric]).values
                lo,hi=np.percentile(weights@delta,[2.5,97.5])
                row.update({metric:p[metric].mean(),metric+"_gain":delta.mean(),metric+"_lo":lo,metric+"_hi":hi})
            out.append(row)
    return pd.DataFrame(out)


def main():
    OUT.mkdir(exist_ok=True)
    summaries,results=[],[]
    for cohort,path in PATHS.items():
        d=stage43.base.zhao() if cohort=="Zhao" else stage43.base.training_data(cohort).assign(dataset=cohort)
        d=d.reset_index(drop=True)
        pairs,first,last=stage43.matched(d)
        lookup=pairs.groupby(ID).indices
        stats={"common28":[],"stored":[]}
        count=0
        for person,ix,stored in stream(path,d):
            if person not in lookup:
                continue
            x=stored-stored.mean(axis=1,keepdims=True)
            stats["common28"].append(screen(x))
            stats["stored"].append(screen(stored))
            idx=lookup[person]
            i,j=np.searchsorted(ix,first[idx]),np.searchsorted(ix,last[idx])
            assert np.array_equal(ix[i],first[idx]) and np.array_equal(ix[j],last[idx])
            count+=len(idx)
            for target in CENTRAL:
                for row in utility(x,d.rating.values[ix],i,j,target):
                    results.append(dict(person=person,cohort=cohort,pairs=len(idx),**row))
        assert count==len(pairs)
        print(cohort,count,len(stats["stored"]),flush=True)
        for key,v in stats.items():
            summaries.extend(aggregate(v,cohort,key))
    table=pd.DataFrame(summaries)
    table.to_csv(OUT/"screen.csv",index=False)
    utility_table=summarize_utility(results)
    utility_table.to_csv(OUT/"utility.csv",index=False)
    print(table.query("montage=='common28' and target=='Cz' and cohort=='Zhao'").sort_values("corr",ascending=False)[
        ["site","corr","scale_corr","sd_pct","evoked_ratio","individual_match"]].round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(1):
        main()
