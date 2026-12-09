"""Replay the four confirmatory paired intervals using only an extracted evaluation bundle.

python source/specbridge_v2/offline_confirmation.py --package . --out replayed_confirmation.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_baseline(root,seed,method):
    aliases={"B":["B.npz","b.npz","b_oof.npz"],"B_G":["B_G.npz","BG.npz","bg.npz","bg_oof.npz"]}
    folder=root/"provenance/frozen_baselines"/f"seed-{seed}"
    for name in aliases[method]:
        p=folder/name
        if p.is_file():return p
    raise FileNotFoundError(f"Missing frozen prediction for {seed} {method} at {folder}")


def main(package,out):
    e=package/"execution"
    kit=package/"kit/inputs/anchor_only/dec07audit/work/s0-v32-20261202/SpectroGen_S0"
    sys.path.insert(0,str(kit))
    from score_s0 import score
    with np.load(kit/"train_with_source_params.npz",allow_pickle=False) as z:
        if set(z["split"])!={"train"}:raise ValueError("Training-only OOF roster required")
        ids,sp,fold,y,m,axis=(z[k] for k in ["sample_id","species","fold","raman","raman_mask","raman_axis"])
    lock=json.loads((e/"lock.json").read_text(encoding="utf-8"))
    frames=[]
    for seed in [2026,2027,2028]:
        rep=e/"reports"/f"seed-{seed}"
        if lock["neural_variant"]!="registered":rep=rep/lock["neural_variant"]
        neural=rep/lock["neural_arm"]/"fp130/correct/published.npz"
        for name,path in [("neural",neural)]+[(m,load_baseline(e,seed,m)) for m in ("B","B_G")]:
            with np.load(path,allow_pickle=False) as z:
                lookup={s:i for i,s in enumerate(z["sample_id"])}
                if len(lookup)!=160 or set(lookup)!=set(ids) or not np.array_equal(z["raman_axis"],axis):raise ValueError(path)
                ix=[lookup[s] for s in ids]
                if not np.array_equal(fold,z["fold"][ix]) or not np.array_equal(sp,z["species"][ix]):raise ValueError(path)
                v=z["pred"][ix]
            _,species,_=score(y,axis,m,ids,sp,fold,v,{})
            frames.append(pd.DataFrame(species).assign(method=name,seed=seed))
    df=pd.concat(frames)
    results=[]
    for name in ("B","B_G"):
        paired=df[df.method=="neural"].merge(df[df.method==name],on=["species","seed","fold"],suffixes=("_n","_b"),validate="one_to_one")
        for k,short in [("rmse","rmse"),("peak_f1","macro_f1")]:
            paired["delta"]=paired[k+"_n"]-paired[k+"_b"]
            averages=paired.groupby(["fold","species"],as_index=False).delta.mean()
            groups=[s.delta.to_numpy() for _,s in averages.groupby("fold")]
            rng=np.random.default_rng(2026)
            sim=sum(rng.choice(g,(10000,len(g)),replace=True).sum(1) for g in groups)/sum(map(len,groups))
            lo,hi=np.quantile(sim,[(1-.9875)/2,1-(1-.9875)/2])
            results.append(dict(endpoint=short,comparator=name,delta=averages.delta.mean(),lower=lo,upper=hi))
    calculated=pd.DataFrame(results)
    actual=pd.read_csv(e/"reports/confirmation_contrasts.csv")
    check=calculated.merge(actual[actual.comparator.isin(["B","B_G"])],on=["endpoint","comparator"],validate="one_to_one",suffixes=("_replay","_archived"))
    if len(check)!=4:raise ValueError("Expected four registered contrasts")
    for field in ("delta","lower","upper"):
        if not np.allclose(check[field+"_replay"],check[field+"_archived"],atol=1e-10,rtol=0):raise ValueError(field+" regression failed")
    check.to_csv(out,index=False)
    print("Replayed four confidence intervals from three seeds and two matched baselines.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--package",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();main(a.package.resolve(),a.out)
