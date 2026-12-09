"""Pair registered arms, controls and frozen baselines on identical specimen releases."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .scoring import AXIS,Roster,paired,summarize,write_table

def reader(r,path,key):
    with np.load(path,allow_pickle=False) as z:
        idx=r.indices(z["sample_id"])
        if len(idx)!=160 or not np.array_equal(z["raman_axis"],AXIS): raise ValueError(f"Invalid specimen roster or Raman axis: {path}")
        if "fold" in z and not np.array_equal(r.folds[idx],z["fold"]):raise ValueError(f"Fold mismatch: {path}")
        out=np.empty((160,625))
        out[idx]=z[key]
        return out


def build(r,run,seed):
    o=run/f"reports/seed-{seed}"
    cache={}
    def metrics(path,key):
        if (path,key) not in cache:
            v=reader(r,path,key);idx=np.arange(160);s,t,u=r.measure(idx,v)
            by,m=summarize(s);rank,top=r.ranks(idx,v)
            cache[path,key]=(by,m,s,t,u,rank,top)
        return cache[path,key]
    descriptors=[]
    new_birth_pairs=[]; draft=[]; bank=[]; cross=[]
    grand=run/"reports"
    for point in ("fp130","fp100"):
        arms={}
        for name in ("S0","S0p"):
            path=run/"anchors_2026"/name/f"amplitude_{point}.npz"
            if path.is_file():arms[name]=(path,"pred")
        for arm in ("S1a","S1b","S2","birth-off","S3a","S3b","S4"):
            path=o/arm/point/"correct/published.npz"
            if path.is_file():arms[arm]=(path,"pred")
        for method in ("S0","S0p","S4"):
            for m in ("M3","equal","pure_donor","B05","B10","amplitude"):
                path=o/"controls"/method/m/point/"published.npz"
                if path.is_file():arms[f"{method}/{m}"]=(path,"pred")
        assets=run/"baseline_paths.json"
        if assets.is_file():
            for key,n in (("b","B"),("bg","B_G"),("b200plus50","B200+50")):
                raw=json.loads(assets.read_text())[str(seed)].get(key)
                portable=run/f"provenance/frozen_baselines/seed-{seed}/{key}.npz"
                path=portable if portable.is_file() else (Path(raw) if raw else None)
                if path is not None and path.is_file():arms[n]=(path,"pred")
        for ref,cand in [("S0","S0p"),("S0","S1a"),("S0p","S1b"),("S1a","S1b"),("S1b","S2"),
                         ("birth-off","S3a"),("birth-off","S3b"),("S3a","S3b"),("S2","S4")]+[
                (base,arm) for arm in ("S1a","S1b","S2","birth-off","S3a","S3b","S4")
                for base in ["B","B_G","B200+50"]+[("S0" if arm=="S1a" else ("S4" if arm=="S4" else "S0p"))+"/"+n for n in ["M3","equal","pure_donor","B05","B10","amplitude"]]]:
            if ref not in arms or cand not in arms:continue
            x,ma,s,t,u,rank,top=metrics(*arms[ref]);y,mb,ss,tt,uu,rk,tp=metrics(*arms[cand])
            cost,ev=paired(t,tt,s,ss,u,uu)
            target=o/"comparisons"/point/(ref.replace("/","_")+"_to_"+cand)
            by=x.merge(y,on=["species","fold"],suffixes=("_ref","_cand"),validate="one_to_one")
            for k in ma:by["delta_"+k]=by[k+"_cand"]-by[k+"_ref"]
            write_table(target/"by_species.csv",by)
            write_table(target/"peak_changes.csv",ev)
            rank=rank.merge(rk,on=["sample_id","species","fold"],suffixes=("_ref","_cand"))
            rank["entered"]=(rank.top1_cand==1)&(rank.top1_ref==0); rank["lost"]=(rank.top1_cand==0)&(rank.top1_ref==1)
            write_table(target/"rank_changes.csv",rank)
            delta=dict(seed=seed,point=point,reference=ref,candidate=cand,delta_top1=tp-top,entered_top1=int(rank.entered.sum()),left_top1=int(rank.lost.sum()),
                       **{"delta_"+k:mb[k]-ma[k] for k in ma},reference_fp=ma["actual_fp"],candidate_fp=mb["actual_fp"])
            descriptors.append(delta)
            cost=cost.assign(seed=seed,point=point,reference=ref,candidate=cand)
            write_table(target/"peak_budget.csv",cost)
            if ref in ("birth-off","S3a") and cand in ("S3a","S3b"):new_birth_pairs.append(cost)
            if (ref,cand) in (("S0","S0p"),("S0","S1a"),("S0p","S1b"),("S1a","S1b")):cross.append(cost)
        if "S2" in arms:
            summary=pd.read_csv(o/"S2/summary.csv");draft.append(summary[(summary.point==point)&(summary.fold.astype(str)=="pooled")])
    if descriptors:write_table(o/"paired_contrasts.csv",descriptors)
    if cross:write_table(o/"matrix_2x2_paired.csv",pd.concat(cross))
    if new_birth_pairs:
        within=[pd.read_csv(o/arm/"paired.csv").assign(candidate_arm=arm) for arm in ("birth-off","S3a","S3b") if (o/arm/"paired.csv").is_file()]
        write_table(o/"birth_paired.csv",pd.concat(within+new_birth_pairs,ignore_index=True))
        if seed==2026:write_table(grand/"birth_paired.csv",pd.concat(within+new_birth_pairs,ignore_index=True))
    if draft:write_table(o/"draft_controls.csv",pd.concat(draft))
    un=[pd.read_csv(o/x/"unmatched_predictions.csv") for x in ("birth-off","S3a","S3b") if (o/x/"unmatched_predictions.csv").is_file()]
    if un:write_table(o/"unmatched_predictions.csv",pd.concat(un))
    # A nonempty row always represents a real measured pair.
    from .interactions import run as interaction
    interaction(o)
    return len(descriptors)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("bundle","run"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seed",type=int,default=2026)
    a=p.parse_args();print(build(Roster(a.bundle),a.run,a.seed))
