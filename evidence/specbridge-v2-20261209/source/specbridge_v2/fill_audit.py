"""Evaluate the S2 fill switch on prespecified specimens and paired measurement supports."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .scoring import AXIS,Roster,write_table,summarize

def build(bundle,run):
    r=Roster(bundle)
    root=run/"reports/seed-2026/S2"
    donors={}
    for method in ("S0","S0p"):
        tab=pd.read_csv(run/"anchors_2026"/method/"amplitude_donor_replay.csv").set_index("sample_id")
        donors[method]=np.array([r.lookup[tab.at[s,"donor_id"]] for s in r.ids])
    mask=r.table["raman_mask"]
    old=(~mask[donors["S0"]]).any(1)
    new=(~mask[donors["S0p"]]).any(1)
    assert old.sum()==30
    selected=pd.DataFrame(dict(sample_id=r.ids,species=r.species,fold=r.folds,legacy_donor=r.ids[donors["S0"]],
                               density_donor=r.ids[donors["S0p"]],legacy_fill=old,density_fill=new,
                               filled_bins_in_truth_support=(mask & ~mask[donors["S0p"]]).sum(1)))
    write_table(root/"fill_roster.csv",selected)
    from score_s0 import score
    rows=[]
    for pt in ("fp130","fp100","raw050"):
        arrays={}
        for condition in ("correct","no_fill"):
            with np.load(root/pt/condition/"published.npz",allow_pickle=False) as z:
                v=np.empty_like(r.table["raman"],dtype=float);v[r.indices(z["sample_id"])]=z["pred"];arrays[condition]=v
        for name,keep in [("all",np.ones(160,dtype=bool)),("legacy_fill",old),("density_fill",new),("density_fully_covered",~new)]:
            for support,scoring_mask in [("official_measured",mask),("both_observed",mask & mask[donors["S0p"]])]:
                idx=np.flatnonzero(keep & scoring_mask.any(1))
                series={}
                for condition,v in arrays.items():
                    _,_,m=score(r.table["raman"][idx],AXIS,scoring_mask[idx],r.ids[idx],r.species[idx],r.folds[idx],v[idx],{})
                    series[condition]=m
                a,b=series["no_fill"],series["correct"]
                rows.append(dict(point=pt,stratum=name,support=support,n_specimens=len(idx),n_species=len(set(r.species[idx])),
                          rmse_with_fill=b["rmse"],rmse_without_fill=a["rmse"],delta_rmse=b["rmse"]-a["rmse"],
                          f1_with_fill=b["peak_f1"],f1_without_fill=a["peak_f1"],delta_f1=b["peak_f1"]-a["peak_f1"],
                          fp_with_fill=b["fp_per_spectrum"],fp_without_fill=a["fp_per_spectrum"],delta_fp=b["fp_per_spectrum"]-a["fp_per_spectrum"]))
    write_table(root/"fill_sensitivity.csv",rows)
    return rows
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("bundle","run"):p.add_argument("--"+k,required=True,type=Path)
    a=p.parse_args();build(a.bundle,a.run)
