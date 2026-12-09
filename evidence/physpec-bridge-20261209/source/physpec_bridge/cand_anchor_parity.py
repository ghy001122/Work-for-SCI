"""Check the new foundation generator against every archived B10 spectrum and gain."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from specbridge_v2.data import Cohort
from specbridge_v2.scoring import Roster,write_table
from .asset import Assets,fit_g


def replay(bundle,run,archive):
    d=Cohort(bundle,2026)
    r=Roster(bundle)
    traces=[]
    for method in ("S0p","S4"):
        ref=archive/"reports/seed-2026/controls"/method
        threshold=pd.read_csv(ref/"thresholds.csv")
        original={}
        for point in ("fp130","fp100"):
            with np.load(ref/"B10"/point/"published.npz",allow_pickle=False) as z:
                original[point]=dict(zip(z["sample_id"],z["pred"]))
        for fold in range(4):
            fit=np.flatnonzero(d.folds!=fold)
            held=np.flatnonzero(d.folds==fold)
            assets=Assets(d,fit,method,2026,run/"asset_cache")
            lookup={i:assets.base_input(i,d.b[i]) for i in held}
            for h in (0,1):
                adapt=held[d.halves[held]!=h]
                score=held[d.halves[held]==h]
                for point in original:
                    subset=threshold[(threshold.fold==fold)&(threshold.control=="B10")&
                                     (threshold.point==point)&(threshold.score_half==h)]
                    if len(subset)!=1:raise ValueError("Ambiguous historical amplitude")
                    expected=float(subset.parameter.iloc[0])
                    actual=fit_g([lookup[i] for i in adapt],adapt,r,point)
                    if not np.isclose(expected,actual,rtol=0,atol=2e-15):
                        raise ValueError("New donor scale differs from the registered fold")
                    diff=np.stack([lookup[i].base(actual,1.)-original[point][d.ids[i]] for i in score])
                    maximum=float(np.max(abs(diff)))
                    if maximum>1e-6:
                        raise ValueError(f"Rebuilt B10 spectrum diverged: {method} {fold} {h} {point} {maximum}")
                    traces.append(dict(seed=2026,foundation=method+"_B10",fold=fold,score_half=h,point=point,
                                      g=actual,archived_g=expected,c_base=1.,n_score_species=len(set(d.species[score])),
                                      n_score_specimens=len(score),bins=625,max_abs_error=maximum,
                                      rms_pointwise_error=float(np.sqrt(np.mean(diff**2)))))
    write_table(run/"final_side/reconstructed_anchor_spectra.csv",traces)
    return pd.DataFrame(traces)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("bundle","run","archive"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        df=replay(a.bundle,a.run,a.archive)
    print(df.groupby(["foundation","point"]).max_abs_error.max().to_string())
