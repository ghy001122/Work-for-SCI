"""Difference in paired editing effects across the preregistered donor systems."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .scoring import write_table


def run(reports):
    files=[]
    for pt in ("fp130","fp100"):
        base=reports/"comparisons"/pt
        left=base/"S0_to_S1a/by_species.csv";right=base/"S0p_to_S1b/by_species.csv"
        if not (left.is_file() and right.is_file()):continue
        data=pd.read_csv(left).merge(pd.read_csv(right),on=["species","fold"],suffixes=("_legacy","_density"),validate="one_to_one")
        for outcome in ("rmse","macro_f1","actual_fp","recall"):
            a=data[f"delta_{outcome}_legacy"]
            b=data[f"delta_{outcome}_density"]
            v=(b-a).to_numpy(); rng=np.random.default_rng(2026)
            by_fold=[v[(data.fold==fold).to_numpy() & np.isfinite(v)] for fold in range(4)]
            n=sum(len(g) for g in by_fold)
            boot=sum(rng.choice(g,(10000,len(g)),replace=True).sum(1) for g in by_fold if len(g))/n
            lo,hi=np.quantile(boot,[.025,.975])
            files.append(dict(point=pt,endpoint=outcome,n_species=n,edit_effect_S0=a.mean(),edit_effect_S0p=b.mean(),
                interaction_density_minus_legacy=float(np.nanmean(v)),lower95=lo,upper95=hi,scope="descriptive development"))
    if files:write_table(reports/"matrix_2x2_interaction.csv",files)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--reports",type=Path,required=True)
    run(p.parse_args().reports)
