"""Audit the initial arm's historical floating quantiles against exact empirical quantiles."""
import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from specbridgex.a_data import random_groups
from specbridge_v2.scoring import summarize,write_table,write_json
from specbridge_v2.train import put_npz
from .calibration import BUDGETS,QUANTILES,W_VALUES,expected_utility,tau_grid,serialized_thresholds
from .training import Predictor
from .train_worker import Study


def roundoff_grid(utility,species):
    positive=[np.asarray(u)[np.isfinite(u)&(u>0.)] for u in utility]
    bysp={}
    for j,(vals,name) in enumerate(zip(positive,species)):
        if len(vals): bysp.setdefault(name,[]).append(j)
    if not bysp: return np.r_[0.,np.full(23,np.inf)]
    xs,ws=[],[]
    for js in bysp.values():
        for j in js:
            xs.append(positive[j]);ws.append(np.full(len(positive[j]),1./(len(bysp)*len(js)*len(positive[j]))))
    x,w=np.concatenate(xs),np.concatenate(ws)
    order=np.argsort(x,kind="stable")
    cdf=np.cumsum(w[order],dtype=np.longdouble)
    ix=np.searchsorted(cdf,np.asarray(QUANTILES,dtype=np.longdouble)*cdf[-1],side="left")
    return np.r_[0.,x[order[np.minimum(ix,len(x)-1)]],np.inf]


def compare_slots(prepared,roster,predictor,fold,scope,step,archive_grid):
    delta=[]
    old=pd.read_csv(archive_grid)
    old_tau=(old.tau_numeric if "tau_numeric" in old else old.tau.replace("ALL_OFF",np.inf)).astype(float)
    lookup=dict(zip(zip(old.score_half,old.point,old.c_base,old.w_mse,old.slot),old_tau))
    for half,budget,adapt,score,batches,g in prepared:
        for c,items in batches.items():
            outputs=predictor(items)
            for w in W_VALUES:
                us=[expected_utility(z,w) for z in outputs]
                legacy=roundoff_grid(us,roster.species[adapt])
                exact=tau_grid(us,roster.species[adapt])
                for j,(x,y) in enumerate(zip(legacy,exact)):
                    archived=lookup[(half,budget,c,w,j)]
                    delta.append(dict(fold=fold,scope=scope,step=step,score_half=half,point=budget,c_base=c,
                              w_mse=w,slot=j,tau_archived=float(archived),tau_floating=float(x),tau_exact=float(y),
                              archived_matches_floating=bool(np.isclose(archived,x,rtol=2e-6,atol=2e-7)),
                              archived_matches_exact=bool(np.isclose(archived,y,rtol=2e-6,atol=2e-7)),
                              different=bool(x!=y)))
    return delta


def checkpoint_audit(bundle,run,arm,seed,device,folds):
    if seed!=2026 or arm!="PhyPeak-Net_S0p_B10_full":
        raise ValueError("The first-arm engineering replay is limited to the registered source")
    run=Path(run)
    args=SimpleNamespace(bundle=bundle,run=run,model="PhyPeak-Net",foundation="S0p_B10",query="full",
                         no_harmonic=False,seed=seed,device=device,repair="original")
    study=Study(args)
    for fold in folds:
        evidence=run/"engineering"/"quantile_replay"/arm/f"fold{fold}"
        if (evidence/"complete.json").exists(): continue
        dest=study.work/f"fold{fold}"
        release=study.releases/f"fold{fold}"
        if not (release/"complete.json").is_file():
            raise FileNotFoundError(f"Awaiting frozen release {release}")
        evidence.mkdir(parents=True,exist_ok=True)
        if not (evidence/"old_release").is_dir():
            shutil.copytree(release,evidence/"old_release")
        study.assets_cache.clear()
        study.inputs_cache.clear()
        fit=np.flatnonzero(study.d.folds!=fold)
        initial_selection=evidence/"old_selected.json"
        if not initial_selection.exists():
            shutil.copy2(dest/"selected.json",initial_selection)
        old_policy=json.loads(initial_selection.read_text(encoding="utf8"))
        slots=[]
        grids_differ=[]
        for j,held in enumerate(random_groups(study.d,fit,seed+fold)):
            scope=f"inner_{j}"
            sub=dest/scope
            backup=evidence/"old_inner"/scope
            if not backup.is_dir():
                shutil.copytree(sub,backup,ignore=shutil.ignore_patterns("*.pt","training.csv"))
            earlier=pd.read_csv(backup/"checkpoints.csv")
            train=np.setdiff1d(fit,held)
            fi=study.held_context(train,held,fold,False)
            halves={s:k%2 for k,s in enumerate(sorted(set(study.d.species[held])))}
            prepared=study.fit_directions(fi,held,np.array([halves[s] for s in study.d.species[held]]),["fp130"])
            all_metrics=[]
            for step in sorted(set(earlier.step)):
                sd=sub/f"eval{step}"
                model=Predictor(sub/f"step{step}.pt",device)
                slots.extend(compare_slots(prepared,study.r,model,fold,scope,int(step),backup/f"eval{step}"/"grid.csv"))
                result,grid,_,receipts,repair=study.evaluate(prepared,fi,model,fold,scope)
                new=result["fp130"]
                with np.load(backup/f"eval{step}"/"heldout.npz",allow_pickle=False) as old:
                    if not np.array_equal(old["sample_id"],new["sample_id"]):
                        raise ValueError("Mismatched inner replay identity")
                    changed=np.count_nonzero(np.any(old["pred"]!=new["pred"],axis=1))
                    delta=np.max(np.abs(old["pred"]-new["pred"]))
                grids_differ.append(dict(fold=fold,scope=scope,step=step,point="fp130",n=len(held),
                                         n_changed=int(changed),max_abs_spectrum_change=float(delta)))
                per,_=summarize(study.r.measure(new["row"],new["pred"],ledger=False)[0])
                ranks,_=study.r.ranks(new["row"],new["pred"],inner=True)
                per["top1"]=per.species.map(ranks.groupby("species").top1.mean()) if len(ranks) else np.nan
                per["step"]=step
                per["scope"]=scope
                all_metrics.append(per)
                put_npz(sd/"heldout.npz",new)
                write_table(sd/"grid.csv",serialized_thresholds(grid))
                write_table(sd/"selection.csv",serialized_thresholds(receipts))
                if repair: write_table(sd/"repair_evidence.csv",study.repair_evidence(repair,model,scope))
            write_table(sub/"checkpoints.csv",pd.concat(all_metrics,ignore_index=True))
        # Training supervision and fitted parameters stay fixed. Only if the corrected
        # inner selection changed update count is the newly selected checkpoint needed.
        study.fold(fold,force=True)
        new_policy=json.loads((dest/"selected.json").read_text(encoding="utf8"))
        nstep=int(new_policy["step"])
        model=Predictor(dest/"outer"/f"step{nstep}.pt",device)
        held=np.flatnonzero(study.d.folds==fold)
        fi=study.held_context(fit,held,fold,True)
        prepared=study.fit_directions(fi,held,study.d.halves[held],BUDGETS)
        slots.extend(compare_slots(prepared,study.r,model,fold,"outer",nstep,evidence/"old_release"/"calibration_grid.csv"))
        for budget in BUDGETS:
            with np.load(evidence/"old_release"/f"{budget}.npz",allow_pickle=False) as old, np.load(release/f"{budget}.npz",allow_pickle=False) as new:
                if not np.array_equal(old["sample_id"],new["sample_id"]):
                    raise ValueError("Mismatched outer replay identity")
                grids_differ.append(dict(fold=fold,scope="outer",step=nstep,point=budget,n=len(held),
                  n_changed=int(np.count_nonzero(np.any(old["pred"]!=new["pred"],axis=1))),
                  max_abs_spectrum_change=float(np.max(np.abs(old["pred"]-new["pred"])))))
        write_table(evidence/"slot_comparison.csv",slots)
        write_table(evidence/"predictions_comparison.csv",grids_differ)
        write_json(evidence/"complete.json",dict(fold=fold,n_threshold_comparisons=len(slots),
                   archived_matches_neither=sum(not (r["archived_matches_exact"] or r["archived_matches_floating"]) for r in slots),
                   n_changed_thresholds=sum(r["different"] for r in slots),old_step=int(old_policy["step"]),
                   corrected_step=nstep,score_side_used_for_selection=False))
        print(f"quantile and spectrum replay complete for fold {fold}",flush=True)
    if all((run/"engineering"/"quantile_replay"/arm/f"fold{f}"/"complete.json").exists() for f in range(4)):
        from .report_arm import report_arm
        report_arm(bundle,run,arm,seed)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--bundle",required=True,type=Path)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--arm",default="PhyPeak-Net_S0p_B10_full")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--fold",type=int,choices=range(4))
    a=p.parse_args()
    torch.set_num_threads(1)
    checkpoint_audit(a.bundle,a.run,a.arm,a.seed,a.device,range(4) if a.fold is None else [a.fold])
