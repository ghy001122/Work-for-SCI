"""Independent numerical replay using the archived scorer, raw releases and measured masks."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from base import C,T,CFG,RUN,read,write,corpus,COND,js
import independent_scoring as ind
ind.CACHE=C
checks={};largest=0.
def check(group,a,b,tol=2e-8):
    global largest
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float))
    if not np.array_equal(np.isnan(a),np.isnan(b)):raise AssertionError((group,"missing values"))
    valid=np.isfinite(a)&np.isfinite(b);diff=np.max(np.abs(a[valid]-b[valid])) if valid.any() else 0
    if diff>tol:raise AssertionError((group,diff,a.ravel()[:4],b.ravel()[:4]))
    largest=max(largest,float(diff));checks[group]=checks.get(group,0)+int(a.size)
def run(report_path=RUN/"reports/VERIFIED.json"):
    d=corpus();p0=C/"internal_truth.npz"
    if not p0.exists():write(p0,ids=d["ids"],species=d["species"],fold=d["fold"],gallery_query=d["gallery_query"],axis=np.arange(180,1430,2),raman=d["y"],mask=d["ym"])
    internal=ind.Measurements("internal_truth.npz")
    tab=pd.read_csv(T/"table2_robustness.csv");one=pd.read_csv(T/"table1_main_comparison.csv");basics=list(ind.BASIC);ct=list(ind.COUNTS)
    nr=0;event_maps={}
    for p,pt in enumerate(("fp130","fp100")):
        methods=tab[tab.point==pt].method.unique()
        hist=read(C/f"history_clean_p{p}.npz");folds=[read(C/f"release_f{f}_p{p}.npz") for f in range(4)]
        for a in methods:
            rows=tab[(tab.point==pt)&(tab.method==a)].set_index("condition");recomputed={}
            for c,cond in enumerate(COND):
                if cond not in rows.index:continue
                if a in folds[0]:
                    y=np.empty((160,625),"f")
                    for z in folds:
                        m=z["c"]==c;y[z["i"][m]]=z[a][m]
                elif a=="B":y=d["B"][c]
                elif a in ("S4_B10","old_Transformer"):y=d["prior"][int(a=="old_Transformer"),p,c]
                else:y=hist["MLP" if a=="old_MLP" else a]
                sp,hits,agg=internal.internal(y);keys=basics+ct+["n_species","n_specimens","n_top1"]
                if p==0 and a in ("F","A","C","D","MLP","det","perm1","perm2","perm3"):event_maps[a,cond]=hits
                check("table2 scoring",rows.loc[cond,keys].to_numpy(),[agg[k] for k in keys])
                if c==0:
                    published=one[(one.point==pt)&(one.method==a)].iloc[0]
                    check("table1 scoring",published[keys].to_numpy(),[agg[k] for k in keys])
                recomputed[cond]=[agg[k] for k in basics];nr+=1
            if len(recomputed)==5:
                for k,subset in [("masks_mean",COND[1:3]),("noise_mean",COND[3:]),("four_degradations_mean",COND[1:])]:
                    check("equal condition means",rows.loc[k,basics],np.mean([recomputed[c] for c in subset],axis=0))
    packed=pd.read_csv(T/"step1_amplitude_diagnostic.csv",dtype={"fold":str})
    for f in range(4):
        z=read(C/f"release_diagnostic{f}.npz");ix=np.array([np.flatnonzero(d["ids"]==s)[0] for s in z["ids"]])
        for j,arm in enumerate(z["arms"]):
            for c,cond in enumerate(COND):
                target=packed[(packed.fold==str(f))&(packed.arm==arm)&(packed.condition==cond)].iloc[0];counts=[]
                for i,y in zip(ix,z["pred"][j,c]):
                    tp=fp=0
                    from scipy.optimize import linear_sum_assignment
                    for l,r,truth in internal.sections[i]:
                        pred=ind.peaks(y[l:r].astype(float))+l;matched=0
                        if len(pred) and len(truth):
                            ds=abs(truth[:,None]-pred);a,b=linear_sum_assignment(np.where(ds<=4,ds/4.,min(ds.shape)+1));matched=(ds[a,b]<=4).sum()
                        tp+=matched;fp+=len(pred)-matched
                    counts.append((tp,fp,internal.trues[i]-tp,np.sqrt(np.mean((y[d["ym"][i]].astype(float)-d["y"][i,d["ym"][i]])**2))))
                sm=pd.DataFrame(counts,columns=["tp","fp","fn","rmse"]);sm["species"]=d["species"][ix];sp=ind.group(sm,["species"])
                check("amplitude complete-spectrum replay",target[["tp","fp","zero_n","macro_f1","rmse"]],[sm.tp.sum(),sm.fp.sum(),(sm.tp+sm.fp==0).sum(),sp.macro_f1.mean(),sp.rmse.mean()])
    seal=json.loads((C/"seal_retrospective.json").read_text())
    for name,sha in seal["predictions"].items():assert hashlib.sha256((C/name).read_bytes()).hexdigest()==sha
    ext=ind.Measurements("external_truth.npz");x=ext.a;bg=read(C/"history_external_BG.npz");et=pd.read_csv(T/"table4_retrospective_risk.csv")
    for p,pt in enumerate(("fp130","fp100")):
        z=read(C/f"release_external_p{p}.npz");lookup={s:i for i,s in enumerate(z["ids"])};ids=[lookup[s] for s in x["ids"]]
        for arm,rows in et[(et.section=="retrospective")&(et.point==pt)].groupby("method"):
            if arm=="B_G":
                idx={s:i for i,s in enumerate(bg["ids"])};yp=bg["BG"+str(p)][[idx[s] for s in x["ids"]]]
            else:yp=z[arm][ids]
            sm,_=ext.measure(yp);sm["wave"]=x["wave"]
            for r in rows.itertuples():
                sub=sm if r.wave=="union" else sm[sm.wave==int(r.wave)]
                if r.population=="common392":sub=sub[~sub.ids.isin(["R250003","R250132"])]
                ss=ind.group(sub,["species","wave"]).groupby(level=0)[["macro_f1","rmse","recall","actual_fp"]].mean()
                chk=list(ss);check("table4 external metrics",[getattr(r,k) for k in chk],ss.mean().to_numpy())
                check("table4 actual denominators",[r.n_species,r.n_specimens,r.n_obs],[len(ss),sub.ids.nunique(),len(sub)])
    risks=pd.read_csv(T/"risk_curves.csv");rr=et[et.section=="risk_area"]
    for r in rr.itertuples():
        t=risks[(risks.population==r.population)&(risks.wave==r.wave)&(risks.method==r.method)&(risks.point==r.point)].sort_values("coverage")
        xx=t.coverage.to_numpy();yy=t.specimen_risk.to_numpy();keep=xx>.3
        area=np.trapz(np.r_[np.interp(.3,xx,yy),yy[keep]],np.r_[.3,xx[keep]])
        check("risk integral and complete coverage",[r.raw_area,r.normalized_paurc,r.full_risk],[area,area/.7,yy[-1]])
    ri=pd.read_csv(T/"internal_risk_inputs.csv");re=pd.read_csv(T/"external_observations.csv");re=re[re.method=="F"]
    for (pop,cond,pt),g in risks.groupby(["population","wave","point"]):
        h=ri[(ri.condition==cond)&(ri.point==pt)] if pop=="internal" else re[(re.point==pt)&((~re.repaired) if pop=="common392" else True)]
        each=h.groupby("sample_id",sort=True);pp=each[["tp","fp","fn"]].sum();den=2*pp.tp+pp.fp+pp.fn
        loss=1-(2*pp.tp/den).fillna(1)
        for tag in ("distance","risk","random"):
            vals=np.full(len(loss),loss.mean()) if tag=="random" else loss.iloc[np.argsort(each[tag].first().to_numpy(),kind="stable")].expanding().mean().to_numpy()
            check("risk from specimen-level peak counts",g[g.method==tag].sort_values("coverage").specimen_risk,vals)
    pairs=pd.read_csv(T/"paired_contrasts.csv");sp=pd.read_csv(T/"internal_species.csv")
    for r in pairs.itertuples():
        if r.condition not in COND:continue
        tmp=sp[(sp.point=="fp130")&(sp.condition==r.condition)].pivot(index=["species","fold"],columns="method",values=r.metric)
        arr=(tmp[r.arm]-tmp[r.reference]).to_numpy();check("paired species estimate",r.estimate,np.nanmean(arr))
        if r.metric=="macro_f1" and (r.arm,r.condition) in event_maps and (r.reference,r.condition) in event_maps:
            a,b=event_maps[r.arm,r.condition],event_maps[r.reference,r.condition];common=a.keys()&b.keys()
            offset=np.mean([(abs(a[k]-k[1])-abs(b[k]-k[1]))*2 for k in common]) if common else np.nan
            check("common truth peak changes",[r.gained,r.lost,r.common_peaks,r.common_appd_delta],[len(a.keys()-b.keys()),len(b.keys()-a.keys()),len(common),offset])
    for other in ("A","D","C","MLP","det"):
        piv=sp[sp.point=="fp130"].pivot(index=["species","fold"],columns=["method","condition"],values="macro_f1")
        folds=np.array(piv.index.get_level_values("fold"));rng=np.random.default_rng(20261212)
        draw=np.hstack([rng.choice(np.flatnonzero(folds==f),(10000,sum(folds==f)),replace=True) for f in range(4)])
        for label,conditions in [("clean",["clean"]),("four_degradations_mean",COND[1:])]:
            delta=np.mean([(piv["F",c]-piv[other,c]).to_numpy() for c in conditions],axis=0)
            row=pairs[(pairs.arm=="F")&(pairs.reference==other)&(pairs.condition==label)&(pairs.metric=="macro_f1")].iloc[0]
            check("fold-stratified paired intervals",[row.low,row.high],np.percentile(delta[draw].mean(1),[2.5,97.5]))
    for f in range(4):
        for p in range(2):
            v=read(C/f"evidence_f{f}_p{p}.npz");z=read(C/f"release_f{f}_p{p}.npz");order={(c,i):k for k,(c,i) in enumerate(zip(z["c"],z["i"]))};ix=[order[(c,i)] for c,i in zip(v["c"],v["i"])]
            for arm in ("F","MLP","det","perm1","perm2","perm3"):
                s=np.where(v["legal"],v["score_"+arm],-np.inf);k=s.argmax(1);chosen=np.where(s[np.arange(len(k)),k]>v["cut_"+arm],k,0)
                check("hard release action "+arm,z["slot_"+arm][ix],chosen,0)
                if not np.array_equal(v["ys"][np.arange(len(k)),chosen],z[arm][ix]):raise ValueError("full curve mismatch")
            if not np.array_equal(v["ys"][:,0],z["A"][ix]):raise ValueError("null anchor mismatch")
    maps=pd.read_csv(T/"table3_physics_ablation_efficiency.csv");geo=maps[maps.section=="physical_transport"]
    assert geo.area_error.max()<1e-8 and geo.blind_leak.max()==0 and geo.max_shift.max()<=24 and geo.min_grid_spacing.min()>0
    for arm in ("B","D","A","D_LP","det","MLP","F"):
        cold=read(C/f"release_bench_{arm}.npz");z=read(C/"release_f0_p0.npz");ix={d["ids"][i]:j for j,(i,c) in enumerate(zip(z["i"],z["c"])) if c==0};k=[ix[s] for s in cold["ids"]]
        stored=z[arm][k] if arm!="B" else d["B"][0,z["i"][k]];err=np.max(abs(stored-cold["pred"]))
        check("cold native spectrum parity",err,0,1e-6)
    result=dict(result="PASS",internal_score_panels=nr,numerical_checks=checks,largest_absolute_difference=float(largest),external_original_specimens=392,external_original_observations=734,training_performed=False)
    js(report_path,result);print(json.dumps(result),flush=True)
if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN / "reports/VERIFIED.json")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(args.out)
