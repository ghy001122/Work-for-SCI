"""CPU-only matched-seed amplitudes, low-weight B controls and nested pair curves."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .controls import score_choice
from .data import Cohort,Donors
from .scoring import Roster,summarize,write_table
from .train import nested_pairs,put_json,put_npz


def run(bundle,run,seed,limit=None):
    r=Roster(bundle)
    d=Cohort(bundle,seed)
    output=run/"matched_anchors"/f"seed-{seed}"
    if limit is not None:
        output=output/f"pairs-{limit}"
    metrics=[]
    levels=np.r_[.025,np.arange(1,21)*.05]
    for method,weight in (("S0",.10),("S0p",.05)):
        points={"fp130":1.3,"fp100":1.}
        frozen={}
        if limit is None:
            original=run/"anchors_2026"/method
            scales=pd.read_csv(original/"amplitude_fitted_scales.csv").set_index(["budget","sample_id"])
            ledger=pd.read_csv(original/"amplitude_donor_replay.csv").set_index("sample_id")
            for pt,cap in points.items():
                with np.load(original/f"amplitude_{pt}.npz",allow_pickle=False) as anchor:
                    ix=r.indices(anchor["sample_id"])
                    if len(ix)!=len(d.ids) or not np.array_equal(anchor["raman_axis"],d.axis):
                        raise ValueError("Frozen amplitude anchor identity or spectral axis changed")
                    exact=np.empty((len(ix),len(d.axis)),dtype=anchor["pred"].dtype)
                    exact[ix]=anchor["pred"]
                gain=scales.xs(cap).loc[d.ids,"release_gain"].to_numpy()
                if (gain<=0).any():raise ValueError("Cannot reconstruct an unscaled frozen donor")
                frozen[pt]=(exact,gain)
        spectra={(kind,pt):np.empty((len(d.ids),625),float) for pt in points
                 for kind in ("calibrated","B_inherited","B_recalibrated")}
        thresholds=[]
        donor_ids=np.empty_like(d.ids)
        for fold in range(4):
            fit=np.flatnonzero(d.folds!=fold)
            if limit is not None:
                fit=nested_pairs(d,fit,limit,fold)
            rows=np.flatnonzero(d.folds==fold)
            bank=Donors(d,fit,method)
            q=bank.prepare(rows,bank.fit_scale())
            positive=q["residue"].astype(float)+q["fill"]+q["parts"].astype(float).sum(1)
            donor_ids[rows]=d.ids[q["donor_index"]]
            if frozen:
                if not np.array_equal(donor_ids[rows],ledger.loc[d.ids[rows],"donor_id"].to_numpy()):
                    raise ValueError("Matched-seed branch changed the frozen donor identity")
                exact,gain=frozen["fp130"]
                canonical=exact[rows]/gain[rows,None]
                if not np.allclose(positive,canonical,rtol=1e-5,atol=2e-6):
                    raise ValueError("Independently fitted donor disagrees with frozen positive draft")
                positive=canonical
            for h in range(2):
                train=d.halves[rows]!=h
                held=~train
                train_ids=rows[train]
                names=sorted(set(d.species[train_ids]))
                if len(names)!=11:
                    raise ValueError("Anchor calibration lost its adaptation roster")
                groups={s:j%3 for j,s in enumerate(names)}
                group=np.array([groups[s] for s in d.species[train_ids]])
                variants={}
                for w in (0.,weight):
                    # The amplitude function is frozen on fit species. No parameter
                    # is refit on the 11 calibration species; prediction of each of
                    # the three held groups uses that same disjoint estimator.
                    candidates=[]
                    for scale in levels:
                        pred=np.empty((len(train_ids),625))
                        for j in range(3):
                            select=group==j
                            pred[select]=(1-w)*positive[train][select]*scale+w*d.b[train_ids[select]]
                        candidates.append(pred)
                    variants[w]=candidates
                for pt,budget in points.items():
                    released={}
                    for w in (0.,weight):
                        best,ok=score_choice(r,train_ids,variants[w],levels,budget,False)
                        released[w]=best[0]
                        thresholds.append(dict(method=method,fold=fold,score_half=h,point=pt,B_weight=w,
                                               gain=best[0],adapt_fp=best[1],adapt_recall=best[2],feasible=ok,
                                               training_species=len(set(d.species[fit])),adapt_species=11,
                                               adapt_groups="|".join(f"{s}={groups[s]}" for s in names)))
                    base=positive[held]*released[0.]
                    if frozen:
                        exact,gain=frozen[pt]
                        if not np.allclose(gain[rows[held]],released[0.],rtol=0,atol=1e-12):
                            raise ValueError("Ordinary 11/11 recalibration changed the frozen simple gain")
                        base=exact[rows[held]]
                    b=d.b[rows[held]].astype(float)
                    spectra["calibrated",pt][rows[held]]=base
                    spectra["B_inherited",pt][rows[held]]=(1-weight)*base+weight*b
                    spectra["B_recalibrated",pt][rows[held]]=(1-weight)*positive[held]*released[weight]+weight*b
        dest=output/method
        for (kind,pt),pred in spectra.items():
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite same-seed B anchor")
            location=dest/kind/pt
            put_npz(location/"published.npz",dict(sample_id=d.ids,fold=d.folds,species=d.species,raman_axis=d.axis,
                    seed=np.array(seed),pred=pred,donor_id=donor_ids))
            idx=np.arange(len(d.ids))
            ss,t,fp=r.measure(idx,pred)
            species,stats=summarize(ss)
            ranks,top=r.ranks(idx,pred)
            metrics.append(dict(seed=seed,method=method,point=pt,kind=kind,top1=top,**stats,
                                hard341=int((t.hard341&t.hit).sum()),same_seed_B=d.baseline_path,
                                B_weight=0. if kind=="calibrated" else weight))
            write_table(location/"species.csv",species)
            write_table(location/"ranks.csv",ranks)
        write_table(dest/"thresholds.csv",thresholds)
    write_table(output/"summary.csv",metrics)
    put_json(output/"COMPLETE.json",dict(seed=seed,baseline=d.baseline_path,methods=["S0","S0p"],limit=limit))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--limit-specimens",type=int)
    args=parser.parse_args()
    run(args.bundle,args.run,args.seed,args.limit_specimens)
