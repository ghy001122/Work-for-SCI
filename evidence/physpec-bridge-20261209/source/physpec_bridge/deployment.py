"""Fit seed-2026 all-species deployment assets and calibrate on species-out-of-fold predictions."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from specbridge_v2.data import Cohort
from specbridge_v2.scoring import Roster, summarize, write_json, write_table
from .asset import Assets, FastDonors, fit_g, training_background
from .calibration import BUDGETS, C_VALUES, calibrate, composite, choose_checkpoint
from .simple_worker import SimpleFoundation, positive_donors
from .train_worker import Study
from .training import TrainingData, Predictor, train_head
from .classic_deploy import fit_deploy as fit_classic


def cross_g(sources, r, point):
    idx=np.arange(len(r.ids))
    groups={s:j%3 for j,s in enumerate(sorted(set(r.species)))}
    codes=np.array([groups[s] for s in r.species])
    gains=np.zeros(len(idx))
    for c in range(3):
        fit=idx[codes!=c]
        gains[codes==c]=fit_g([sources[i] for i in fit],fit,r,BUDGETS[point])
    return gains


def deployment_step(run,arm):
    root=run/"training/seed-2026"/arm
    records=pd.concat([pd.read_csv(root/f"fold{f}"/f"inner_{k}"/"checkpoints.csv")
                       for f in range(4) for k in range(3)],ignore_index=True)
    metrics=records.groupby(["step","species"])[["rmse","macro_f1","actual_fp"]].mean().groupby("step").mean().reset_index()
    metrics["Q"]=(metrics.macro_f1-.18)/.02+(.122-metrics.rmse)/.002
    selected,_=choose_checkpoint(records)
    return selected,metrics


def fit_action(run,bundle,r,d,lock,query,device):
    ref=lock["neural"]
    arm=lock["neural_arm"] if query=="full" else lock["no_query_arm"]
    dest=run/"deployment"/arm
    if (dest/"deploy.json").exists():return dest
    args=SimpleNamespace(seed=2026,bundle=bundle,run=run,device=device,query=query,model=ref["model"],
                         foundation=ref["foundation"],repair=ref["repair"],no_harmonic=False)
    study=Study(args,d,r)
    rows=np.arange(len(d.ids))
    dest.mkdir(exist_ok=True,parents=True)
    sources={}
    models={}
    for f in range(4):
        fit,held=rows[d.folds!=f],rows[d.folds==f]
        assets=Assets(d,fit,args.foundation,2026,cache_dir=run/"asset_cache")
        sources.update({i:assets.base_input(i,d.b[i]) for i in held})
        fold_dir=run/"training/seed-2026"/arm/f"fold{f}"
        step=json.loads((fold_dir/"selected.json").read_text())["step"]
        models[f]=Predictor(fold_dir/"outer"/f"step{step}.pt",device)
    selections={}
    for point in BUDGETS:
        gs=cross_g(sources,r,point)
        prepared={}
        for cb in C_VALUES:
            items=[sources[i].build(gs[i],cb,reserve=study.reserve) for i in rows]
            z=[None]*len(rows)
            for f,model in models.items():
                held=rows[d.folds==f]
                for i,value in zip(held,model([items[i] for i in held])):z[i]=value
            prepared[cb]=(items,z)
        choice,grid=calibrate(prepared,r,rows,point)
        g=fit_g([sources[i] for i in rows],rows,r,BUDGETS[point])
        selections[point]=dict(c_base=float(choice["c_base"]),w_mse=float(choice["w_mse"]),g=g,
             tau="ALL_OFF" if np.isinf(choice["tau"]) else float(choice["tau"]),slot=int(choice["slot"]),
             infeasible=choice["infeasible"],actual_oof_fp=choice["actual_fp"])
        write_table(dest/(point+"_oof_grid.csv"),grid)
    best,steps=deployment_step(run,arm)
    write_table(dest/"training_step_choice.csv",steps)
    examples=study.examples(rows,-1)
    trace=train_head(TrainingData(examples,device),args.model,query,True,study.cross_weight,2026,[best],dest,device)
    write_table(dest/"training_curve.csv",trace)
    assets=Assets(d,rows,args.foundation,2026,cache_dir=run/"asset_cache")
    assets.save(dest/"library.npz")
    write_json(dest/"deploy.json",dict(arm=arm,step=best,checkpoint=f"step{best}.pt",reserve=study.reserve,
               fit_species=88,release=selections,external_adaptation=False,fit_ids=list(map(str,d.ids)),query=query))
    return dest


def mean_b_area(data,rows):
    s=data.species[rows]
    area=data.b[rows].sum(1,dtype=float)
    return np.mean([area[s==name].mean() for name in np.unique(s)])


def fit_simple(run,r,d,arm):
    dest=run/"deployment"/arm
    if (dest/"deploy.json").exists():return dest
    dest.mkdir(parents=True,exist_ok=True)
    rows=np.arange(len(r.ids))
    method=arm.split("_")[0]
    spec={}
    background={}
    for f in range(4):
        fit,held=rows[d.folds!=f],rows[d.folds==f]
        spec.update(positive_donors(d,fit,held,method))
        low=training_background(d,fit)
        background.update({i:low for i in held})
    def object_at(i,area):
        bg=None
        if arm.endswith("B10"):bg=d.b[i]
        if arm.endswith("LP10"):
            base=background[i]
            bg=base*(area/base.sum()) if base.sum()>0 else base
        return SimpleFoundation(i,spec[i][0],bg)
    groups={s:j%3 for j,s in enumerate(sorted(set(d.species)))}
    codes=np.array([groups[s] for s in d.species])
    selections={}
    for point,limit in BUDGETS.items():
        candidates=[1.] if arm in ("S0","S0p") else C_VALUES
        drafts={cb:np.zeros((len(rows),625)) for cb in candidates}
        for c in range(3):
            fit,held=rows[codes!=c],rows[codes==c]
            area=mean_b_area(d,fit)
            gain=fit_g([object_at(i,area) for i in fit],fit,r,limit)
            for cb in candidates:drafts[cb][held]=[object_at(i,area).base(gain,cb) for i in held]
        results=[]
        for cb,out in drafts.items():
            _,m=summarize(r.measure(rows,out,ledger=False)[0])
            results.append(dict(c_base=cb,Q=composite(m),**m))
        ok=[x for x in results if x["actual_fp"]<=limit]
        key=lambda x:(-x["Q"],-x["recall"],x["actual_fp"],-x["c_base"])
        best=min(ok,key=key) if ok else min(results,key=lambda x:(x["actual_fp"],*key(x)))
        selected=fit_g([object_at(i,mean_b_area(d,rows)) for i in rows],rows,r,limit)
        selections[point]=dict(c_base=best["c_base"],g=selected,infeasible=not bool(ok),actual_oof_fp=best["actual_fp"])
    # S0 uses the original nearest-foreign-IR rule. Plain donor models need no learned peak dictionary.
    from specbridge_v2.training import learn_ranker
    ranker=learn_ranker(d,rows) if method=="S4" else None
    bank=FastDonors(d,rows,method,ranker)
    pars=bank.fit_scale()
    arrays={"fit_ids":d.ids,"fit_rows":rows,"method":np.array(method),"background":training_background(d,rows),
            "B_area":mean_b_area(d,rows),**{"scale_"+k:v for k,v in pars.items()}}
    if ranker:arrays.update({"ranker_"+k:v for k,v in ranker.items()})
    np.savez_compressed(dest/"library.npz",**arrays)
    write_json(dest/"deploy.json",dict(arm=arm,fit_species=88,release=selections,external_adaptation=False))
    return dest


def deploy(bundle,run,device):
    torch.set_num_threads(1)
    r,d=Roster(bundle),Cohort(bundle,2026)
    lock=json.loads((run/"lock_physpec.json").read_text())
    a=fit_action(run,bundle,r,d,lock,"full",device)
    n=fit_action(run,bundle,r,d,lock,"none",device)
    s=fit_simple(run,r,d,lock["simple_arm"])
    root=Path(os.environ.get("SBV2_ROOT","/root/autodl-tmp/Work_for_SCI")) if os.name!="nt" else Path(__file__).resolve().parents[1]
    old=root/"runs/autodl/s0-v32-seed2026-20261202/stripe/seed-2026"
    panel=dict(locked_neural=str(a),locked_simple=str(s),no_action_same_c_g=str(a),no_query_same_capacity=str(n))
    for role,folder in [("B","B_full"),("B_G","BG_full")]:
        path=old/folder/"full/frozen.json"
        if os.environ.get("PHYSPEC_FULL_BASELINES"):
            path=Path(os.environ["PHYSPEC_FULL_BASELINES"])/("B" if role=="B" else "BG")/"frozen.json"
        if not path.is_file() or not (path.parent/"epoch_200/model.pth").is_file():
            raise FileNotFoundError(path)
        meta=json.loads(path.read_text())
        if set(meta["train_ids"])!=set(d.ids):raise ValueError(f"{role} 88-species identity mismatch")
        panel[role]=str(path)
    for name in ("PLS2","1D-CNN-Bridge","1D-VAE","1D-ResUNet"):
        target=run/"deployment/classic"/name
        if not (target/"deploy.json").exists():fit_classic(bundle,run,name,"cpu" if name=="PLS2" else device)
        panel[name]=str(target)
    write_json(run/"deployment/roles.json",dict(seed=2026,fit_species=88,roles=panel))
    ext=json.loads((run/"external/registration_status.json").read_text())
    if ext["eligibility"]!="remain_sealed":
        from .external_predict import seal_predictions
        seal_predictions(run,bundle,panel,device)
        from .external_score import release
        release(run)
    else:
        write_json(run/"deployment/external_state.json",dict(blind_state="sealed",distinct_qualified=0,
                   eligible_specimen_predictions=0,roles_fitted=len(panel),unblind_events=0))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("bundle","run"):p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    deploy(a.bundle,a.run,a.device)
