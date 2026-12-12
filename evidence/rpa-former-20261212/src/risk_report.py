"""Specimen-weighted coverage with frozen thresholds, matched predictions and clustered intervals."""
import numpy as np
import pandas as pd
from base import *
from retroscore import aggregate
from score_internal import group
def collapse(sm):
    g=sm.groupby("sample_id",sort=True);v=g[["tp","fp","fn"]].sum();den=2*v.tp+v.fp+v.fn
    v["loss"]=1-(2*v.tp/den).fillna(1);v["species"]=g.species.first();v["risk"]=g.risk.first();v["distance"]=g.distance.first();v["risk_cut"]=g.risk_cut.first()
    v["fold"]=g.fold.first() if "fold" in sm else 0
    return v
def area(loss):
    values=np.cumsum(loss)/np.arange(1,len(loss)+1);xx=np.arange(1,len(loss)+1)/len(loss)
    use=xx>.30;raw=np.trapz(np.r_[np.interp(.30,xx,values),values[use]],np.r_[.30,xx[use]])
    return raw,raw/.7
def metrics(sm,external):
    if len(sm)==0:return dict(n_species=0,n_top1=0,n_obs=0,n_specimens=0,macro_f1=np.nan,rmse=np.nan,recall=np.nan,actual_fp=np.nan,top1=np.nan)
    if external:
        species=aggregate(sm);top=np.nan;nq=0
    else:
        species=group(sm);top=species.top1.mean();nq=sm.top1.count()
    return dict(n_species=sm.species.nunique(),n_top1=nq,n_obs=len(sm),n_specimens=sm.sample_id.nunique(),macro_f1=species.macro_f1.mean(),rmse=species.rmse.mean(),recall=species.recall.mean(),actual_fp=species.actual_fp.mean(),top1=top)
def interval(v):
    s=v.species.to_numpy();fold=v.fold.to_numpy();rng=np.random.default_rng(20261212)
    ss,idx=np.unique(s,return_inverse=True);ff=np.array([fold[np.flatnonzero(idx==i)[0]] for i in range(len(ss))])
    by=[np.flatnonzero(ff==k) for k in np.unique(ff)]
    loss=v.loss.to_numpy();risk=v.risk.to_numpy();dist=v.distance.to_numpy()
    # The secondary uncertainty calculation resamples complete species with replacement.
    out=[]
    for _ in range(10000):
        u=np.bincount(np.concatenate([rng.choice(z,len(z)) for z in by]),minlength=len(ss));ii=np.repeat(np.arange(len(s)),u[idx])
        e=loss[ii];a=area(e[np.argsort(risk[ii],kind="stable")])[1];b=area(e[np.argsort(dist[ii],kind="stable")])[1]
        out.append((a-b,a-e.mean()))
    return np.quantile(out,[.025,.975],axis=0)
def run():
    internal=pd.read_csv(T/"internal_risk_inputs.csv");external=pd.read_csv(T/"external_observations.csv");external=external[external.method=="F"]
    sets=[("internal",c,pt,g,False) for (pt,c),g in internal.groupby(["point","condition"])]
    for pt,g in external.groupby("point"):
        sets.extend([("common392","union",pt,g[~g.repaired],True),("repair394","union",pt,g,True)])
    rows=[];curves=[]
    for pop,cond,pt,sm,is_ext in sets:
        v=collapse(sm);n=len(v);loss=v.loss.to_numpy()
        def emit(section,method,**kw):return dict(section=section,population=pop,wave=cond,point=pt,method=method,**kw)
        orders={k:np.argsort(v[k].to_numpy(),kind="stable") for k in ("risk","distance")}
        boot=interval(v) if pt=="fp130" and (pop=="common392" or pop=="internal" and cond=="clean") else None
        for key,order in list(orders.items())+[("random",np.arange(n))]:
            if key=="random":cum=np.full(n,loss.mean());raw=.70*loss.mean();norm=loss.mean()
            else:
                ordered=loss[order];cum=np.cumsum(ordered)/np.arange(1,n+1);raw,norm=area(ordered)
            rr=emit("risk_area",key,raw_area=raw,normalized_paurc=norm,n_specimens=n,full_risk=loss.mean());rows.append(rr)
            if boot is not None and key=="risk":
                for j,ref in enumerate(("distance","random")):
                    cmp=norm-(area(loss[orders["distance"]])[1] if j==0 else loss.mean())
                    rows.append(emit("risk_paired_area","risk",reference=ref,estimate=cmp,low=boot[0,j],high=boot[1,j],n_specimens=n))
            curves.extend(emit("curve",key,coverage=(j+1)/n,specimen_risk=r) for j,r in enumerate(cum))
            for fraction in (.3,.5,1.):
                k=max(1,int(np.ceil(n*fraction)))
                if key=="random" and fraction<1:
                    # Exact expected specimen loss. Discrete macro metrics/roster sizes are Monte Carlo expectations.
                    rng=np.random.default_rng(6271);sums=[]
                    for _ in range(64):sums.append(metrics(sm[sm.sample_id.isin(v.index[rng.choice(n,k,replace=False)])],is_ext))
                    met=pd.DataFrame(sums).mean().to_dict()
                else:met=metrics(sm[sm.sample_id.isin(v.index[order[:k]])],is_ext)
                rows.append(emit("risk_fixed_coverage",key,coverage=k/n,target_coverage=fraction,specimen_risk=cum[k-1],send_for_measurement=n-k,**met))
        keep=v.index[v.risk<=v.risk_cut];met=metrics(sm[sm.sample_id.isin(keep)],is_ext)
        rows.append(emit("frozen_risk_threshold","risk",coverage=len(keep)/n,target_coverage=.5,send_for_measurement=n-len(keep),specimen_risk=v.loc[keep].loss.mean(),**met))
    df=pd.DataFrame(rows);df.to_csv(T/"risk_results.csv",index=False);pd.DataFrame(curves).to_csv(T/"risk_curves.csv",index=False)
    pd.concat([pd.read_csv(T/"retrospective_results.csv"),df],ignore_index=True).to_csv(T/"table4_retrospective_risk.csv",index=False)
    print("risk coverage panels",len(sets),flush=True)
if __name__=="__main__":run()
