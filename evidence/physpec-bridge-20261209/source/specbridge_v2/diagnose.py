"""Add a separately labelled same-weight attention intervention to a finished fold."""
import argparse
import csv
from pathlib import Path
import numpy as np

from .train import activity, export_scope, load_predictor, put_json


def replay(run,bundle,arm,fold,seed,device,variant="registered"):
    base=run/"main"/f"seed-{seed}"
    if variant!="registered":
        base=base/variant
    root=base/arm/f"fold{fold}"
    p=load_predictor(bundle,root/"model.pt",device)
    d=p.data
    held=np.flatnonzero(d.folds==fold)
    export_scope(p,held,root/"outer",True,refresh_fixed=True)
    activity(root,d)
    if seed==2026 and arm in ("S1a","S1b") and variant=="registered":
        method=p.state["donor_method"]
        ref=run/"anchors_2026"/method
        raw=p.prepare(held)
        orig=raw["parts"].sum(1)+raw["residue"]+raw["fill"]
        settings=list(csv.DictReader((ref/"amplitude_fitted_scales.csv").open(encoding="utf-8-sig")))
        proof={}
        for point,budget in (("fp100",1.),("fp130",1.3)):
            gains={r["sample_id"]:float(r["release_gain"]) for r in settings if float(r["budget"])==budget}
            same_gain=orig*np.array([gains[str(s)] for s in d.ids[held]])[:,None]
            with np.load(ref/f"amplitude_{point}.npz",allow_pickle=False) as z:
                m={s:j for j,s in enumerate(z["sample_id"])}
                expected=z["pred"][[m[s] for s in d.ids[held]]]
            error=float(abs(same_gain-expected).max())
            if error>1e-6:
                raise ValueError(f"{method} identity differs at inherited gain by {error}")
            proof[point]=dict(max_abs=error,specimens=len(held))
        put_json(root/"identity_vs_frozen_amplitude.json",proof)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--bundle",type=Path,required=True)
    ap.add_argument("--arm",required=True)
    ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--fold",type=int,required=True)
    ap.add_argument("--variant",default="registered")
    ap.add_argument("--device",default="cpu")
    a=ap.parse_args()
    if a.device=="cpu":
        import torch
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled=False
    replay(a.run,a.bundle,a.arm,a.fold,a.seed,a.device,a.variant)
