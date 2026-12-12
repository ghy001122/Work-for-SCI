"""Score released 625-point curves with the original matcher and fixed gallery."""
import json
import numpy as np
import pandas as pd
from base import *
from physpec_bridge.geometry import peak_records
PRIOR=RUN.parent/"LogPhyMoE-Sprint"
POINTS=("fp130","fp100")
CURRENT=("D","C","A","F","MLP","det","historical27","single_linear","D_LP","A_LP","perm1","perm2","perm3")
CLASSIC=("B_G","PLS2","1D-CNN-Bridge","1D-VAE","1D-ResUNet","S4-Lite10","S4_LP10","MLP","samepool_det")
def assemble(p):
    d=corpus();ys={k:np.empty((5,160,625),"f") for k in CURRENT};action={};anc=[];aux={}
    for f in range(4):
        a=read(C/f"release_f{f}_p{p}.npz");ii,cs=a["i"],a["c"]
        if len(set(zip(ii,cs)))!=200:raise ValueError("incomplete release")
        for k in ys:ys[k][cs,ii]=a[k]
        for k in list(a):
            if k.startswith(("action_","slot_")) or k in ("risk","risk_cut","raw","donors"):
                if k not in aux:aux[k]=np.empty((5,160)+a[k].shape[1:],a[k].dtype)
                aux[k][cs,ii]=a[k]
    ys["B"]=d["B"];ys["S4_B10"]=d["prior"][0,p];ys["old_Transformer"]=d["prior"][1,p]
    base=C/f"history_clean_p{p}.npz"
    if base.exists():hist=read(base)
    else:
        hist={}
        for k in (*CLASSIC,"single_log","challenger","historical27","single_linear"):
            loc=PRIOR/"cache/releases/seed2026"/POINTS[p]/(k+".npz")
            if loc.exists():
                v=read(loc);assert np.array_equal(v["sample_id"],d["ids"]);hist[k]=v["pred"]
        write(base,**hist)
    parity={}
    for a,b in [("D","single_log"),("C","challenger"),("single_linear","single_linear"),("historical27","historical27")]:
        parity[a]=float(np.max(abs(ys[a][0]-hist[b])))
    for k in CLASSIC:
        if k in hist:ys[("old_MLP" if k=="MLP" else k)]=hist[k][None]
    return ys,aux,parity
def add_top(frame,preds,d):
    top=np.full(len(preds),np.nan)
    for f in range(4):
        ix=np.flatnonzero((d["fold"]==f)&~d["gallery_query"]);g=ix[np.argsort(d["species"][ix],kind="stable")]
        assert len(g)==22
        ids=np.flatnonzero((d["fold"]==f)&d["gallery_query"]);m=d["ym"][g].all(0)
        lib=d["y"][g][:,m].astype(float);lib/=np.linalg.norm(lib,axis=1)[:,None]
        qs=preds[ids][:,m].astype(float)
        top[ids]=((np.linalg.norm(qs,axis=1)>0)&(d["species"][g[(qs@lib.T).argmax(1)]]==d["species"][ids])).astype(float)
    frame["top1"]=top
def group(sm):
    g=sm.groupby("species",sort=True)
    out=g[["tp","fp","fn"]].sum()
    den=2*out.tp+out.fp+out.fn;out["macro_f1"]=(2*out.tp/den).fillna(1)
    out["rmse"]=g.rmse.mean();out["actual_fp"]=out.fp/g.size();out["recall"]=out.tp/(out.tp+out.fn)
    out["top1"]=g.top1.mean();out["zero_rate"]=g.zero.mean();out["fold"]=g.fold.first()
    return out
def summary(sm,sp):
    return dict(**sp[["macro_f1","rmse","actual_fp","recall","top1","zero_rate"]].mean().to_dict(),**sm[["tp","fp","fn"]].sum().to_dict(),n_specimens=len(sm),n_species=len(sp),n_top1=int(sm.top1.count()),n_top1_species=int(sp.top1.count()),zero_specimens=int(sm.zero.sum()),pooled_zero_rate=sm.zero.mean(),n_truth=int((sm.tp+sm.fn).sum()),edits=int(sm.edited.sum()))
def run():
    d=corpus();smp=[];species=[];overall=[];foldrows=[];events=[];unmatched=[];parities={};riskrows=[]
    for p,pt in enumerate(POINTS):
        ys,aux,par=assemble(p);parities[pt]=par
        for k,preds in ys.items():
            for c,spec in enumerate(preds):
                cond=COND[c];metrics=[];peaks=[];false=[];proms=[]
                for i,row in enumerate(spec):
                    tr=truth(i);cnt,hits,miss=tr.evaluate(row,True);found=dict(hits);ts=[int(RAMAN[j]) for _,_,t in tr.sections for j in t]
                    metrics.append([int(cnt[0]),int(cnt[1]),len(ts)-int(cnt[0]),np.sqrt(cnt[2])])
                    if p==0 and k in ("A","D","F","MLP","C","det","perm1","perm2","perm3","S4_B10"):
                        peaks.extend((d["ids"][i],d["species"][i],d["fold"][i],u,found.get(u,np.nan),cond,k) for u in ts)
                        false.extend((d["ids"][i],w,cond,k) for w in miss)
                    if k=="S4_B10" and p==0:
                        pr=[v.prominence for v in peak_records(row,d["ym"][i],.10)]
                        proms.append(np.median(pr) if pr else np.nan)
                sm=pd.DataFrame(metrics,columns=["tp","fp","fn","rmse"])
                sm=sm.assign(sample_id=d["ids"],species=d["species"],fold=d["fold"],condition=cond,point=pt,method=k,zero=sm.tp+sm.fp==0)
                sm["edited"]=aux["slot_"+k][c]!=0 if "slot_"+k in aux else False
                if "slot_"+k in aux:
                    act=aux["action_"+k][c];sm["choice"]=aux["slot_"+k][c];sm["donor_rank"]=act[:,0]+1;sm["band"]=act[:,1];sm["warp"]=act[:,2];sm["step"]=act[:,3];sm["selected_donor"]=d["ids"][aux["donors"][c,np.arange(160),act[:,0]]]
                if proms:sm["median_detected_prominence"]=proms
                if k in ("A","F","MLP","det"):sm["primary_donor"]=d["ids"][aux["donors"][c,:,0]];sm["primary_log_amp"]=aux["raw"][c]
                add_top(sm,spec,d);sp=group(sm);key=dict(point=pt,condition=cond,method=k)
                overall.append(dict(**key,**summary(sm,sp)))
                foldrows.extend(dict(**key,fold=f,**summary(sm[sm.fold==f],sp[sp.fold==f])) for f in range(4))
                smp.append(sm);species.append(sp.reset_index().assign(**key));events.extend(peaks);unmatched.extend(false)
                if k=="F":
                    rf=sm.copy();rf["risk"]=aux["risk"][c,:,0];rf["distance"]=aux["risk"][c,:,1];rf["risk_cut"]=aux["risk_cut"][c];riskrows.append(rf)
    js(CFG/"clean_parity.json",parities)
    if max(parities[pt]["D"] for pt in POINTS)>1e-7:raise ValueError("Historical D parity "+str(parities))
    sm=pd.concat(smp,ignore_index=True);sp=pd.concat(species,ignore_index=True);agg=pd.DataFrame(overall);fg=pd.DataFrame(foldrows)
    sm.to_csv(T/"internal_specimens.csv",index=False);sp.to_csv(T/"internal_species.csv",index=False);fg.to_csv(T/"internal_folds.csv",index=False)
    pd.DataFrame(events,columns=["sample_id","species","fold","true_cm","pred_cm","condition","method"]).to_csv(T/"internal_truth_peaks.csv",index=False)
    pd.DataFrame(unmatched,columns=["sample_id","pred_cm","condition","method"]).to_csv(T/"internal_unmatched_peaks.csv",index=False)
    pd.concat(riskrows,ignore_index=True).to_csv(T/"internal_risk_inputs.csv",index=False)
    agg[agg.condition=="clean"].to_csv(T/"table1_main_comparison.csv",index=False)
    meanrows=[]
    for (pt,k),g in agg.groupby(["point","method"]):
        if len(g)!=5:continue
        for name,conds in [("masks_mean",COND[1:3]),("noise_mean",COND[3:]),("four_degradations_mean",COND[1:])]:
            x=g[g.condition.isin(conds)]
            row=x.select_dtypes("number").mean().to_dict();meanrows.append(dict(point=pt,method=k,condition=name,**row))
    rob=pd.concat([agg,pd.DataFrame(meanrows)],ignore_index=True);rob.to_csv(T/"table2_robustness.csv",index=False)
    print(agg[(agg.point=="fp130")&agg.method.isin(["F","MLP","D","A","C"])].pivot(index="condition",columns="method",values="macro_f1").to_string());print("clean parity",parities,flush=True)
if __name__=="__main__":run()
