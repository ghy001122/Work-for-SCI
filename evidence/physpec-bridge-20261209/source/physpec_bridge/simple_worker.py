"""Six independently calibrated simple candidates with training-only selection receipts."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from specbridgex.a_data import random_groups
from specbridge_v2.data import Cohort, amplitude
from specbridge_v2.scoring import Roster,summarize,write_table
from specbridge_v2.training import learn_ranker
from specbridge_v2.train import put_npz,put_json
from .asset import FastDonors,training_background,fit_g
from .calibration import BUDGETS,C_VALUES,composite


ARMS=("S0","S0p","S0p_B10","S4_B10","S0p_LP10","S4_LP10")


class SimpleFoundation:
    def __init__(self,index,donor_spectrum,bg=None):
        self.index=int(index)
        self.donor=donor_spectrum
        self.bg=bg

    def base(self,g,c):
        if self.bg is None:
            return g*self.donor
        return .90*g*c*self.donor+.10*self.bg


def positive_donors(data,fit,rows,method):
    fit,rows=np.asarray(fit),np.asarray(rows)
    if set(data.species[fit]) & set(data.species[rows]):
        raise ValueError("Simple donor assets contain a query species")
    ranker=learn_ranker(data,fit) if method=="S4" else None
    bank=FastDonors(data,fit,method,ranker)
    scale=bank.fit_scale()
    donors={}
    for i in rows:
        j,features,mean,_=bank.lookup(int(i))
        spectrum=np.where(data.mask[j],data.raman[j],mean).astype(float)
        donors[int(i)]=(float(amplitude(scale,features))*spectrum,data.ids[j])
    return donors


def simple_directions(data,roster,donors,background,arm,rows,half_labels,original_b,budgets):
    """Use only the supplied adaptation half for the LP area scale, g fit, and c choice."""
    model=arm.split("_")[0]
    if arm not in ARMS: raise ValueError(arm)
    outputs={pt:[] for pt in budgets}
    receipts=[]
    for half in (0,1):
        adapt=rows[half_labels!=half]
        score=rows[half_labels==half]
        groupmap={s:j%3 for j,s in enumerate(sorted(set(data.species[adapt])))}
        group=np.array([groupmap[s] for s in data.species[adapt]])

        def foundations(ids,scale_ids):
            if arm in ("S0","S0p"):
                backgrounds=[None]*len(ids)
            elif not original_b:
                # Within an outer train fold, legal B and its calibration area are unavailable.
                backgrounds=[background]*len(ids)
            elif arm.endswith("B10"):
                backgrounds=data.b[ids]
            else:
                species=data.species[scale_ids]
                area=data.b[scale_ids].astype(float).sum(axis=1)
                avg=np.mean([area[species==s].mean() for s in np.unique(species)])
                low=background*(avg/background.sum()) if background.sum()>0. else background
                backgrounds=[low]*len(ids)
            return [SimpleFoundation(i,donors[model][i][0],b) for i,b in zip(ids,backgrounds)]

        contexts=[(adapt[group!=k],foundations(adapt[group!=k],adapt[group!=k]),group==k,
                   foundations(adapt[group==k],adapt[group!=k])) for k in range(3)]
        final=foundations(adapt,adapt)
        held=foundations(score,adapt)
        for pt in budgets:
            candidates=[]
            contexts_with_gain=[(m,c,fit_g(f,fit,roster,BUDGETS[pt])) for fit,f,m,c in contexts]
            for c in ((1.,) if arm in ("S0","S0p") else C_VALUES):
                pred=np.zeros((len(adapt),625),float)
                for use,objects,gain in contexts_with_gain:
                    pred[use]=np.stack([fi.base(gain,c) for fi in objects])
                _,m=summarize(roster.measure(adapt,pred,ledger=False)[0])
                candidates.append(dict(c_base=c,Q=composite(m),**m))
            ok=[r for r in candidates if r["actual_fp"]<=BUDGETS[pt]]
            rank=lambda r:(-r["Q"],-r["recall"],r["actual_fp"],-r["c_base"])
            choice=min(ok,key=rank) if ok else min(candidates,key=lambda r:(r["actual_fp"],*rank(r)))
            gain=fit_g(final,adapt,roster,BUDGETS[pt])
            c=choice["c_base"]
            pred=np.stack([i.base(gain,c) for i in held])
            ref=np.stack([i.base(gain,1.) for i in held])
            outputs[pt].append(dict(row=score,sample_id=data.ids[score],species=data.species[score],
                              pred=pred,swap=pred,no_action_same_cg=pred,no_action_c1_same_g=ref,
                              c_base=np.full(len(score),c),g=np.full(len(score),gain),
                              donor_id=np.array([donors[model][int(i)][1] for i in score]),
                              action_count=np.zeros(len(score),int),half=np.full(len(score),half),
                              adaptation_fp=np.full(len(score),choice["actual_fp"]),adaptation_feasible=np.full(len(score),bool(ok)),
                              infeasible=np.full(len(score),not bool(ok))))
            receipts.append(dict(point=pt,score_half=half,g=gain,c_base=c,adapt_fp=choice["actual_fp"],
                             adapt_Q=choice["Q"],infeasible=not bool(ok),adapt_ids="|".join(data.ids[adapt])))
    by_point={}
    for pt,blocks in outputs.items():
        order=np.argsort(np.concatenate([b["row"] for b in blocks]))
        by_point[pt]={k:np.concatenate([b[k] for b in blocks])[order] for k in blocks[0]}
    return by_point,receipts


def run_simple(bundle,run,seed=2026,arms=ARMS,folds=range(4),mode="both"):
    """Write inner selection receipts and/or frozen external-half predictions."""
    run=Path(run)
    portable_map=run/"baseline_paths.json"
    mapping=os.environ.get("SPB_V2_BASELINES") or (portable_map if portable_map.exists() else None)
    data,roster=Cohort(bundle,seed,mapping),Roster(bundle)
    inner=(mode in ("both","inner"))
    external=(mode in ("both","outer"))
    for fold in folds:
        train=np.flatnonzero(data.folds!=fold)
        score=np.flatnonzero(data.folds==fold)
        scopes=[]
        if inner:
            for k,held in enumerate(random_groups(data,train,seed+fold)):
                halves={s:j%2 for j,s in enumerate(sorted(set(data.species[held])))}
                scopes.append((f"inner_{k}",np.setdiff1d(train,held),held,np.array([halves[s] for s in data.species[held]])))
        if external: scopes.append(("outer",train,score,data.halves[score]))
        for scope,fit,held,halves in scopes:
            pending=[]
            for a in arms:
                target=(run/"releases"/f"seed-{seed}"/a/f"fold{fold}" if scope=="outer"
                        else run/"training"/f"seed-{seed}"/a/f"fold{fold}"/scope)
                if not (target/"complete.json").is_file(): pending.append((a,target))
            if not pending: continue
            donors={m:positive_donors(data,fit,held,m) for m in sorted({arm.split("_")[0] for arm,_ in pending})}
            bg=training_background(data,fit)
            for arm,dest in pending:
                preds,params=simple_directions(data,roster,donors,bg,arm,held,halves,
                                    scope=="outer",list(BUDGETS) if scope=="outer" else ["fp130"])
                for pt,arr in preds.items():
                    if scope=="outer":
                        arr["raman_axis"]=data.axis
                        put_npz(dest/f"{pt}.npz",arr)
                    else:
                        species,_=summarize(roster.measure(arr["row"],arr["pred"],ledger=False)[0])
                        ranks,_=roster.ranks(arr["row"],arr["pred"],inner=True)
                        species["top1"]=species.species.map(ranks.groupby("species").top1.mean()) if len(ranks) else np.nan
                        write_table(dest/"inner_species.csv",species)
                write_table(dest/"thresholds.csv",params)
                put_json(dest/"complete.json",dict(arm=arm,fold=fold,scope=scope,seed=seed,
                                                   fit_species=sorted(set(data.species[fit]))))
                print(f"{arm} seed={seed} fold={fold} {scope} complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",required=True,type=Path)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--arm",choices=list(ARMS)+["all"],default="all")
    p.add_argument("--fold",type=int,choices=range(4))
    p.add_argument("--mode",choices=["both","inner","outer"],default="both")
    a=p.parse_args()
    run_simple(a.bundle,a.run,a.seed,ARMS if a.arm=="all" else [a.arm],
               range(4) if a.fold is None else [a.fold],a.mode)
