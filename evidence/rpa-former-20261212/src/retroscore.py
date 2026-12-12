"""One post-seal pass through the previously revealed external spectra."""
import datetime,hashlib,json
import numpy as np
import pandas as pd
from base import *
from physpec_bridge.geometry import Truth
from score_internal import POINTS
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def aggregate(m):
    g=m.groupby(["species","wave"])
    x=g[["tp","fp","fn"]].sum();x["rmse"]=g.rmse.mean();x["actual_fp"]=x.fp/g.size()
    den=2*x.tp+x.fp+x.fn;x["macro_f1"]=(2*x.tp/den).fillna(1);x["recall"]=x.tp/(x.tp+x.fn)
    return x[["macro_f1","rmse","actual_fp","recall"]].groupby(level=0).mean()
def run():
    seal=json.loads((C/"seal_retrospective.json").read_text());old=RUN.parent/"physpec-final-11-table4"
    z=[read(C/f"release_external_p{p}.npz") for p in (0,1)]
    for name,sha in seal["predictions"].items():
        if digest(C/name)!=sha:raise ValueError("changed IR-only seal")
    check={};bgcache=C/"history_external_BG.npz"
    bgs=read(bgcache) if bgcache.exists() else {}
    for p,pt in enumerate(POINTS):
        if "BG"+str(p) not in bgs:
            aa=read(old/f"external/sealed_available_392/B_G/{pt}.npz");bgs["ids"]=aa["sample_id"];bgs["BG"+str(p)]=aa["pred"]
        ix={s:i for i,s in enumerate(z[p]["ids"])};normal=np.flatnonzero(~z[p]["repaired"])
        assert len(normal)==392
        if not (C/"external_truth.npz").exists():
            for current,history in [("B","B"),("S4_B10","locked_simple")]:
                orig=read(old/f"external/sealed_available_392/{history}/{pt}.npz");assert set(orig["sample_id"])==set(z[p]["ids"][normal])
                order=[ix[s] for s in orig["sample_id"]]
                err=float(np.max(np.abs(z[p][current][order]-orig["pred"])));check[pt+"_"+current]=err
                if err>1e-6:raise ValueError("normal external parity")
    if not bgcache.exists():write(bgcache,**bgs)
    source=C/"external_truth.npz"
    if not source.exists():
        receipt=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),kind="one retrospective scoring access to previously revealed truth",forecast_seal=digest(C/"seal_retrospective.json"),normal_parity=check)
        path=CFG/"RETROSPECTIVE_ACCESS.json"
        if path.exists():
            if json.loads(path.read_text())["forecast_seal"]!=receipt["forecast_seal"]:raise ValueError("bound to different forecasts")
        else:js(path,receipt)
        a=read(RUN.parent/"LogPhyMoE-Sprint/cache/replay_external_truth.npz")
        write(source,**a)
    else:a=read(source)
    assert len(a["ids"])==736 and np.array_equal(a["axis"],RAMAN)
    records=[];per=[];summ=[];pairs=[];bgix={s:i for i,s in enumerate(bgs["ids"])}
    for p,pt in enumerate(POINTS):
        z0=z[p];lookup={s:i for i,s in enumerate(z0["ids"])}
        for j,(sid,s,w,obs) in enumerate(zip(a["ids"],a["species"],a["wave"],a["observation"])):
            n=lookup[sid];tr=Truth(a["raman"][j],a["mask"][j]);nt=sum(len(t) for l,r,t in tr.sections)
            for tag in ("F","A","D","C","B","B_G","S4_B10","old_Transformer"):
                if tag=="B_G" and sid not in bgix:continue
                x=bgs["BG"+str(p)][bgix[sid]] if tag=="B_G" else z0[tag][n];m=tr.evaluate(x)
                records.append(dict(point=pt,method=tag,sample_id=sid,observation_id=obs,species=s,wave=w,quality=a["quality"][j],tp=int(m[0]),fp=int(m[1]),fn=nt-int(m[0]),rmse=np.sqrt(m[2]),risk=z0["risk"][n,0],distance=z0["risk"][n,1],risk_cut=z0["risk_cut"][n],repaired=bool(z0["repaired"][n])))
    frame=pd.DataFrame(records);frame.to_csv(T/"external_observations.csv",index=False);rng=np.random.default_rng(20261212)
    for pop,part in [("common392",frame[~frame.repaired]),("repair394",frame)]:
        for (pt,k),h in part.groupby(["point","method"]):
            for wave in (532,780,785,"union"):
                m=h if wave=="union" else h[h.wave==wave];s=aggregate(m);original=frame[(frame.point==pt)&(frame.method=="F")]
                orig=original if wave=="union" else original[original.wave==wave];tag=dict(point=pt,method=k,population=pop,wave=str(wave))
                summ.append(dict(section="retrospective",**tag,**s.mean().to_dict(),top1=np.nan,n_top1=0,n_species=len(s),n_specimens=m.sample_id.nunique(),n_obs=len(m),registered_species=orig.species.nunique(),registered_specimens=orig.sample_id.nunique(),registered_obs=len(orig),n_recall_species=s.recall.count(),tp=m.tp.sum(),fp=m.fp.sum(),fn=m.fn.sum()))
                per.append(s.reset_index().assign(**tag))
    sp=pd.concat(per,ignore_index=True)
    for (pt,pop,w),data in sp.groupby(["point","population","wave"]):
        aa=data[data.method=="F"].set_index("species")
        for ref in ("D","C","A","B","B_G","S4_B10","old_Transformer"):
            bb=data[data.method==ref].set_index("species");ids=aa.index.intersection(bb.index)
            # Follow the role's actual saved IDs, including any role with full coverage.
            ax=aa.loc[ids];bx=bb.loc[ids]
            if ref=="B_G" and pop=="repair394" and len(bgix)<394:
                x=frame[(frame.point==pt)&(frame.method=="F")&~frame.repaired];ax=aggregate(x if w=="union" else x[x.wave==int(w)]).loc[ids]
            draw=rng.integers(len(ids),size=(10000,len(ids)))
            for metric in ("macro_f1","rmse","actual_fp","recall"):
                delta=(ax[metric]-bx[metric]).to_numpy();vals=np.nanmean(delta[draw],axis=1);lo,hi=np.nanquantile(vals,[.025,.975])
                pairs.append(dict(section="retrospective_paired",point=pt,population=pop,wave=w,method="F",reference=ref,metric=metric,estimate=np.nanmean(delta),low=lo,high=hi,n_species=len(ids)))
    sp.to_csv(T/"external_species.csv",index=False);pd.DataFrame(summ+pairs).to_csv(T/"retrospective_results.csv",index=False)
    print(pd.DataFrame(summ).query("population=='common392' and point=='fp130' and wave=='union'")[["method","macro_f1","rmse","n_species","n_specimens","n_obs"]].to_string(index=False),flush=True)
if __name__=="__main__":run()
