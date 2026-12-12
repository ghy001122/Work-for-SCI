"""Fit and select each frontend using only the predeclared inner training and holdout species."""
import numpy as np
import csv
from base import *
from front import getlib,quality
from menu import donors,primary,aligned
def obs_qual(x,m,r,cut):
    inside=(IR>374)&(IR<1428)
    return np.array([1-m.mean(),1-m[inside].mean(),min(r/max(cut,1e-8),8),r])
def choose_cut(grid,groups,ref,budget):
    legal=[]
    for threshold,gg in zip(grid,groups):
        if gg[0]["fp"]>budget+1e-12:continue
        if np.mean([g["fp"] for g in gg[1:]])>np.mean([g["fp"] for g in ref[1:]])+.1+1e-12:continue
        if np.mean([g["zero"] for g in gg[1:]])>np.mean([g["zero"] for g in ref[1:]])+.05+1e-12:continue
        legal.append((mixed(gg),float(threshold),gg))
    if not legal:return np.inf,ref,False
    best=max(legal,key=lambda v:(v[0],v[1]));return best[1],best[2],True
def inner_controls(f):
    d=corpus()
    gain=np.median([scopes()[str(f)+"/nested"+str(j)]["gain_median"] for j in [1,2]])
    ids=[];grids=[[] for _ in DG]
    for g in (1,2):
        l=getlib(f,"nested"+str(g));bg=l.old["lp"]
        for i in l.scope["query"]:
            ids.append(i);x=d["x"][0,0,i];m=d["mask"][0,i]
            ds=donors(d,l.query(0,0,i,"R0"));best=primary(x,m,ds);result={}
            for kk,cut in enumerate(DG):
                y,act=aligned(ds,best,2,cut);key=act is not None
                if key not in result:result[key]=measure(i,gain*y+.1*bg)
                grids[kk].append(result[key])
    metrics=[stat(z,d["species"][ids]) for z in grids]
    ok=[k for k,g in enumerate(metrics) if g["fp"]<=1.3]
    k=max(ok or range(len(DG)),key=lambda j:((0 if ok else -metrics[j]["fp"]),metrics[j]["f1"]/.02-metrics[j]["rmse"]/.002,metrics[j]["recall"],-metrics[j]["fp"],DG[j]))
    return float(gain),float(DG[k])
def guard(a,d):
    return a["f1"]-d["f1"]>=-.003 and a["rmse"]-d["rmse"]<=.001 and a["fp"]<=1.3 and (not np.isfinite(a["top1"]+d["top1"]) or a["top1"]-d["top1"]>=-.015)
def passed(arm,g,ref,orig):
    if not guard(g[0],orig[0]) or any(a["zero"]==1 and b["zero"]<1 for a,b in zip(g,ref)):return False
    diff=lambda key,indices:np.mean([g[k][key]-ref[k][key] for k in indices])
    if arm in ("R0a","R1"):
        df=diff("f1",[1,2]); fp=diff("fp",[1,2]);tp=diff("tp",[1,2]);z=diff("zero",[1,2])
        silent=[k for k in (1,2) if ref[k]["zero"]==1]
        return bool(df>=.005 or (fp<=-.20 and df>=0 and tp>=0) or (z<=-.10 and df>=0 and fp<=.10 and (not silent or any(g[k]["zero"]<1 for k in silent))))
    return bool(diff("f1",[3,4])>=.005 and g[4]["tp"]>=ref[4]["tp"] and diff("f1",[1,2])>=-.005)
def select(f):
    d=corpus();lib=getlib(f,"inner0");lib.fit_all()
    gain,cut=inner_controls(f);ids=np.asarray(lib.scope["query"]);bg=lib.old["lp"]
    rows=[];summary=[];results={};accepted=["R0"];raw={}
    for arm in ("R0","neutral","R0a","R1","R2"):
        group=[];raw[arm]=[]
        for c,cond in enumerate(COND):
            preds=[];metrics=[]
            for i in ids:
                x=d["x"][1,c,i];m=d["mask"][c,i];pool=lib.query(1,c,i,arm);ds=donors(d,pool);best=primary(x,m,ds)
                y,_=aligned(ds,best,2,cut);pred=gain*y+.1*bg;met=measure(i,pred);preds.append(pred);metrics.append(met)
                r=pool["raw"][0] if len(ds) else np.nan
                row=dict(fold=f,scope="inner0",arm=arm,condition=cond,id=d["ids"][i],species=d["species"][i],donor=d["ids"][pool["j"][0]] if len(ds) else "",raw_log_amp=r,floor=r<=np.log(.025),ceiling=r>=np.log(2),tp=met[0],fp=met[1],fn=met[2],rmse=met[3],no_peaks=met[0]+met[1]==0,rough=quality()["rough"][1,c,i])
                if len(ds):
                    for b in range(7):row["z"+str(b+1)]=pool["z"][0,b];row["term"+str(b+1)]=pool["terms"][0,b]
                rows.append(row)
            s=stat(metrics,d["species"][ids]);s["top1"]=top(ids,preds);group.append(s);raw[arm].append(np.asarray(metrics))
            summary.append(dict(fold=f,arm=arm,condition=cond,**s))
        results[arm]=group
        if arm not in ("R0","neutral"):
            ref=max(accepted,key=lambda k:mixed(results[k]))
            if passed(arm,group,results[ref],results["R0"]):accepted.append(arm)
        print("inner validation",f,arm,round(mixed(group),4),"eligible",arm in accepted,flush=True)
    # R3 can be considered only with a clean-guarded downstream high-roughness deficit.
    rr=quality()["rough"][1,4,ids];high=rr>lib.rough_cut
    z=raw["R2"][4];den=2*z[:,0]+z[:,1]+z[:,2];loss=1-np.divide(2*z[:,0],den,out=np.ones(len(z)),where=den>0)
    r3=bool(guard(results["R2"][0],results["R0"][0]) and len(set(d["species"][ids[high]]))>=5 and (~high).any() and loss[high].mean()>loss[~high].mean() and mixed([results["R2"][4]]*5)<mixed([results["R2"][0]]*5))
    front=max(accepted,key=lambda k:mixed(results[k]))
    for path,records in [(T/f"frontend_validation{f}.csv",rows),(T/f"frontend_scores{f}.csv",summary)]:
        with path.open("w",newline="",encoding="utf8") as out:
            writer=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
            writer.writeheader();writer.writerows(records)
    js(CFG/f"front{f}.json",dict(fold=f,selected=front,eligible=accepted,validation_ids=ids,fit_ids=lib.fit,gain=gain,align_cut=cut,rough95=lib.rough_cut,r3_trigger=r3,snr10_above=int(high.sum()),snr10_below=int((~high).sum()),r3_state="requires training-side probe" if r3 else "predicate failed",all_metrics=results))
    print("front locked",f,front,"R3 trigger",r3,flush=True)
