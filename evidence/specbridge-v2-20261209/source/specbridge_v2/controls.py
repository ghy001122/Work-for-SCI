"""Same-identity strong controls, nested adaptation fits and separately calibrated B mixtures."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from specbridgex.anchors import historical_fit,species_mean
from specbridgex.a_release import base_event_set,publish
from .data import Cohort
from .scoring import Roster,AXIS,summarize,write_table
from .release import GRID

EMPTY=(np.zeros((0,625)),np.empty(0),np.empty(0))


def score_choice(roster,idx,candidates,values,budget,strict_high=True):
    choices=[]
    for level,pred in zip(values,candidates):
        _,m=summarize(roster.measure(idx,pred,ledger=False)[0])
        choices.append((level,m["actual_fp"],m["recall"]))
    ok=[r for r in choices if r[1]<=budget+1e-12]
    k=lambda r:(r[2],-r[1],r[0] if strict_high else -r[0])
    return (max(ok,key=k),True) if ok else (min(choices,key=lambda r:(r[1],-r[2],-k(r)[2])),False)


def static_rows(spectra,beta):
    return [base_event_set(s,beta) for s in spectra]


def synth(events,t):
    cutoff="ALL_OFF" if np.isinf(t) else t
    return np.array([publish(e,EMPTY,cutoff)[0] for e in events])


def run_controls(bundle,root,seed,method,history):
    r=Roster(bundle); data=Cohort(bundle,seed)
    old=root/"anchors_2026"/method
    decisions=pd.read_csv(old/"amplitude_donor_replay.csv").set_index("sample_id") if method in ("S0","S0p") else None
    if decisions is None:
        from .release import block
        loc=root/f"main/seed-{seed}/S4"
        decisions=pd.concat([pd.DataFrame({k:v for k,v in block(loc/f"fold{f}/outer/components_correct.npz").items() if k in ("sample_id","donor_id")}) for f in range(4)]).set_index("sample_id")
    model_fit=historical_fit(Path(bundle))
    output=root/f"reports/seed-{seed}/controls"/method
    models=("M3","equal","pure_donor","amplitude","B05","B10")
    preds={(name,pt):np.empty((len(r.ids),625)) for name in models for pt in ["original","fp100","fp130"]}
    ledger=[]
    for f in range(4):
        train=np.flatnonzero(r.folds!=f); held=np.flatnonzero(r.folds==f)
        mean=species_mean(data,train)
        truth=data.raman.astype(float)
        mask=data.mask
        n=mask[train].sum(0)
        fill=np.divide(np.where(mask[train],truth[train],0).sum(0),n,out=np.zeros(625),where=n>0)
        donor=np.zeros_like(truth)
        for i in held:
            j=r.lookup[decisions.at[r.ids[i],"donor_id"]]
            if r.folds[j]==f: raise ValueError("Invalid donor identity")
            donor[i]=np.where(mask[j],truth[j],fill)
        if method in ("S0","S0p"):
            scales=pd.read_csv(old/"amplitude_fitted_scales.csv").drop_duplicates("sample_id").set_index("sample_id")
            amp=np.array([scales.at[s,"amplitude"] for s in r.ids])
        else:
            amp=np.zeros(len(r.ids))
            c=block(loc/f"fold{f}/outer/components_correct.npz")
            amp[r.indices(c["sample_id"])]=c["amplitude"].reshape(-1)
        parts=np.stack([data.b,donor,np.broadcast_to(mean,donor.shape)],-1)
        beta=np.load(history/f"fold{f}/static_event_beta.npy",allow_pickle=False)
        for h in (0,1):
            adapt=held[r.halves[held]!=h]; score=held[r.halves[held]==h]
            gmap={s:j%3 for j,s in enumerate(sorted(set(r.species[adapt])))}
            g=np.array([gmap[s] for s in r.species[adapt]])
            adapt_m3=np.zeros((len(adapt),625))
            for grp in range(3):
                fit=adapt[g!=grp]; use=adapt[g==grp]
                w=model_fit(parts[fit],truth[fit],mask[fit],r.species[fit])
                adapt_m3[g==grp]=parts[use]@w
            w=model_fit(parts[adapt],truth[adapt],mask[adapt],r.species[adapt])
            for name in models:
                if name in ("M3","equal","pure_donor"):
                    a,s={"M3":(adapt_m3,parts[score]@w),"equal":((data.b[adapt]+donor[adapt])/2,(data.b[score]+donor[score])/2),
                         "pure_donor":(donor[adapt],donor[score])}[name]
                    events=static_rows(a,beta)
                    held_events=static_rows(s,beta)
                    candidates=[synth(events,t) for t in GRID]
                    values=GRID; strict_high=True
                else:
                    mix={"amplitude":0.,"B05":.05,"B10":.10}[name]
                    values=np.r_[.025,np.arange(1,21)*.05]
                    def source(indices,gain):
                        return (1-mix)*donor[indices]*amp[indices,None]*gain+mix*data.b[indices]
                    candidates=[source(adapt,t) for t in values]; s=source(score,1.); strict_high=False
                preds[name,"original"][score]=s
                for point,budget in [("fp100",1.),("fp130",1.3)]:
                    chosen,ok=score_choice(r,adapt,candidates,values,budget,strict_high)
                    val=chosen[0]
                    preds[name,point][score]=synth(held_events,val) if strict_high else source(score,val)
                    ledger.append(dict(seed=seed,fold=f,score_half=h,method=method,control=name,point=point,parameter=val,
                                adaptation_fp=chosen[1],adaptation_recall=chosen[2],feasible=ok,
                                fit_species="|".join(sorted(set(r.species[adapt]))),w_b=w[0],w_donor=w[1],w_mean=w[2]))
    results=[]
    for (name,point),pred in preds.items():
        dest=output/name/point;dest.mkdir(parents=True,exist_ok=True)
        idx=np.arange(len(r.ids)); ss,t,u=r.measure(idx,pred);sp,m=summarize(ss);rk,top=r.ranks(idx,pred)
        summary=dict(seed=seed,method=method,arm=name,point=point,point_kind="original" if point=="original" else "recalibrated",**m,
                     top1=top,hard341=int((t.hit&t.hard341).sum()))
        results.append(summary)
        np.savez_compressed(dest/"published.npz",sample_id=r.ids,pred=pred,raman_axis=AXIS)
        write_table(dest/"species.csv",sp);write_table(dest/"ranks.csv",rk)
    write_table(output/"thresholds.csv",ledger);write_table(output/"summary.csv",results)
    print(pd.DataFrame(results).query("point=='fp130'").to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("run","bundle","history"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seed",type=int,default=2026);p.add_argument("--method",choices=["S0","S0p","S4"],required=True)
    a=p.parse_args();run_controls(a.bundle,a.run,a.seed,a.method,a.history)
