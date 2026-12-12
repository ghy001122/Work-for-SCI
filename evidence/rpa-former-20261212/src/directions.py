"""Fold and scored-half comparisons with original gallery hits and common truth peak positions."""
import numpy as np
import pandas as pd
from base import *
from score_internal import group,summary
def run():
    d=corpus();sm=pd.read_csv(T/"internal_specimens.csv");hm=dict(zip(d["ids"],d["half"]))
    sm["score_half"]=sm.sample_id.map(hm);sm.to_csv(T/"internal_specimens.csv",index=False)
    ev=pd.read_csv(T/"internal_truth_peaks.csv");ev["score_half"]=ev.sample_id.map(hm)
    z=sm[(sm.point=="fp130")&sm.method.isin(["F","A","C","D","MLP","det"])]
    rows=[]
    for a,b in [("A","D"),("F","A"),("F","D"),("F","C"),("F","MLP"),("F","det")]:
        both=ev[ev.method.isin([a,b])].pivot(index=["fold","score_half","condition","species","sample_id","true_cm"],columns="method",values="pred_cm").reset_index()
        for (c,f,h),x in z.groupby(["condition","fold","score_half"]):
            g=x[x.method==a];r=x[x.method==b];sa=group(g);sb=group(r);ds=sa.macro_f1-sb.macro_f1
            t=both[(both.condition==c)&(both.fold==f)&(both.score_half==h)];common=t[t[a].notna()&t[b].notna()]
            row=dict(condition=c,fold=f,score_half=h,adapt_half=1-h,arm=a,reference=b,n_species=len(sa),n_specimens=len(g),species_win=(ds>1e-12).sum(),species_tie=(abs(ds)<=1e-12).sum(),species_loss=(ds< -1e-12).sum(),gained=(t[a].notna()&t[b].isna()).sum(),lost=(t[a].isna()&t[b].notna()).sum(),net_tp=g.tp.sum()-r.tp.sum(),n_common=len(common),appd_arm=(common[a]-common.true_cm).abs().mean(),appd_reference=(common[b]-common.true_cm).abs().mean(),n_top1=g.top1.count())
            for k in ("macro_f1","rmse","actual_fp","recall","top1","zero_rate"):row["delta_"+k]=sa[k].mean()-sb[k].mean()
            rows.append(row)
    pd.DataFrame(rows).to_csv(T/"paired_fold_directions.csv",index=False)
if __name__=="__main__":run()
