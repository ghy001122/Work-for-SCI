"""Paired species resampling with one common stratified draw across all five conditions."""
import json
import numpy as np
import pandas as pd
from base import *
def bootstrap_indices(fold):
    rng=np.random.default_rng(20261212)
    return np.column_stack([rng.choice(v,(10000,len(v)),replace=True) for f in sorted(set(fold)) for v in [np.flatnonzero(fold==f)]])
def paired(a,b):
    if len(a)!=len(b) or not np.array_equal(a.index,b.index):raise ValueError("unmatched species")
    delta=np.asarray(a-b,float);return delta
def ci(arr,draw):
    repl=np.nanmean(arr[draw],axis=1);return np.nanquantile(repl,[.025,.975]) if np.isfinite(repl).any() else [np.nan,np.nan]
def run():
    sm=pd.read_csv(T/"internal_specimens.csv");sp=pd.read_csv(T/"internal_species.csv");ev=pd.read_csv(T/"internal_truth_peaks.csv")
    fg=pd.read_csv(T/"internal_folds.csv");tabs=pd.read_csv(T/"table2_robustness.csv");tabs=tabs[tabs.point=="fp130"].set_index(["method","condition"])
    combos=[("A","D"),("F","A"),("F","D"),("F","C"),("F","MLP"),("F","det"),("D_LP","D"),("A_LP","A")]+[("F","perm"+str(t)) for t in (1,2,3)]
    out=[];gates={};lossrows=[]
    for a,b in combos:
        ds={};hstats={};e=ev[ev.method.isin([a,b])]
        if a in set(e.method) and b in set(e.method):
            merge=ev[ev.method==a].merge(ev[ev.method==b],on=["condition","sample_id","species","fold","true_cm"],suffixes=("_a","_b"),validate="one_to_one")
            merge["gain"]=merge.pred_cm_a.notna()&merge.pred_cm_b.isna();merge["lost"]=merge.pred_cm_b.notna()&merge.pred_cm_a.isna()
            merge["common"]=merge.pred_cm_a.notna()&merge.pred_cm_b.notna()
            merge["appd_delta"]=abs(merge.true_cm-merge.pred_cm_a)-abs(merge.true_cm-merge.pred_cm_b)
            hstats=merge.groupby("condition").agg(gained=("gain","sum"),lost=("lost","sum"),common_peaks=("common","sum"),common_appd_delta=("appd_delta","mean")).to_dict("index")
        for c in COND:
            z=sp[(sp.point=="fp130")&(sp.condition==c)];aa=z[z.method==a].set_index("species").sort_index();bb=z[z.method==b].set_index("species").sort_index()
            draw=bootstrap_indices(aa.fold.to_numpy());df=aa.macro_f1-bb.macro_f1
            for metric in ("macro_f1","rmse","actual_fp","recall","top1","zero_rate"):
                diff=paired(aa[metric],bb[metric]);ds[c,metric]=diff;l,h=ci(diff,draw)
                out.append(dict(kind="paired_species",arm=a,reference=b,condition=c,metric=metric,estimate=np.nanmean(diff),low=l,high=h,n=np.isfinite(diff).sum(),win=(df>1e-12).sum(),tie=(abs(df)<=1e-12).sum(),loss=(df< -1e-12).sum(),**hstats.get(c,{})))
            if c=="clean":
                for name,val in df.items():lossrows.append(dict(arm=a,reference=b,species=name,clean_f1_delta=val,fold=int(aa.loc[name,"fold"])))
        for group,cond in [("masks_mean",COND[1:3]),("noise_mean",COND[3:]),("four_degradations_mean",COND[1:])]:
            for m in ("macro_f1","rmse","actual_fp","recall","top1","zero_rate"):
                data=np.nanmean([ds[c,m] for c in cond],axis=0);lo,hi=ci(data,draw)
                out.append(dict(kind="paired_species",arm=a,reference=b,condition=group,metric=m,estimate=np.nanmean(data),low=lo,high=hi,n=np.isfinite(data).sum()))
        def delta(c,k):return tabs.at[(a,c),k]-tabs.at[(b,c),k]
        if a not in ("F","D_LP","A_LP"):continue
        if b not in ("A","D"):continue
        guard=delta("clean","rmse")<=.001 and tabs.at[(a,"clean"),"actual_fp"]<=1.3 and delta("clean","top1")>=-.015
        cw=delta("clean","macro_f1");deg="four_degradations_mean"
        z=fg[(fg.point=="fp130")&fg.condition.isin(["mask25","snr10"])];fa=z[z.method==a].set_index(["condition","fold"]);fb=z[z.method==b].set_index(["condition","fold"])
        silent=((fa.zero_specimens==fa.n_specimens)&(fb.zero_specimens<fb.n_specimens)).any()
        if a=="F":
            terms=[delta("clean","tp")>=3,delta("clean","actual_fp")<=-.05,hstats.get("clean",{}).get("common_appd_delta",np.inf)<=-.5,delta("clean","top1")>=.02]
            routes=dict(clean=cw>=.005 and guard,robust=guard and cw>=-.003 and delta(deg,"macro_f1")>=.010 and delta(deg,"actual_fp")<=.10 and delta(deg,"pooled_zero_rate")<=.05 and min(delta("masks_mean","macro_f1"),delta("noise_mean","macro_f1"))>=-.005 and not silent,composite=guard and cw>=-.003 and delta(deg,"macro_f1")>=-.005 and delta(deg,"actual_fp")<=.10 and not silent and sum(terms)>=2)
        else:routes=dict(lite=guard and cw>=-.005 and min(delta(deg,"macro_f1"),delta("snr10","macro_f1"))>=-.005 and delta(deg,"actual_fp")<=.10 and not silent)
        gates[a+"-"+b]={k:bool(v) for k,v in routes.items()}
    pd.DataFrame(out).to_csv(T/"paired_contrasts.csv",index=False);pd.DataFrame(lossrows).to_csv(T/"clean_species_differences.csv",index=False)
    js(CFG/"engineering_gates.json",gates);print(json.dumps(gates),flush=True)
if __name__=="__main__":run()
