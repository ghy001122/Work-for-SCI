"""Fit a frozen all-training-species deployment rule and seal IR-only predictions."""
import argparse
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import Cohort, Donors, distance
from .release import Composer, adjust
from .train import Predictor, join_parts, put_json, put_npz, put_torch, train_scope, _plain_spectrum


def read_plan(path):
    lock=json.loads(Path(path).read_text(encoding="utf-8-sig"))
    plan=lock.get("deployment",lock)
    simple=plan.get("arm") in ("S0","S0p")
    required=("arm","point","seed") if simple else ("arm","point","td","tb","donor_bias","birth_bias","seed")
    for key in required:
        if key not in plan:
            raise ValueError(f"Missing frozen deployment parameter {key}")
    if plan["point"]!="fp130" or plan["arm"] not in ("S0","S0p","S1a","S1b","S2","S3a","S3b","S4","birth-off"):
        raise ValueError("Expected one frozen deployment configuration")
    return plan


def fit_simple(data,plan,dest):
    ck=dest/plan["arm"]/"model.pt"
    if ck.exists():
        return ck
    sys.path.insert(0,str(data.kit))
    from score_s0 import score
    rows=np.arange(len(data.ids))
    unscaled=np.empty_like(data.raman,dtype=float)
    donor_ids=np.empty_like(data.ids)
    for f in range(4):
        tr,va=rows[data.folds!=f],rows[data.folds==f]
        bank=Donors(data,tr,plan["arm"])
        q=bank.prepare(va,bank.fit_scale())
        unscaled[va]=q["residue"]+q["fill"]+q["parts"].sum(1)
        donor_ids[va]=data.ids[q["donor_index"]]
    gains=np.r_[.025,np.arange(1,21)*.05]
    budget=1.3
    scan=[]
    for gain in gains:
        pred=unscaled*gain
        _,_,metrics=score(data.raman,data.axis,data.mask,data.ids,data.species,data.folds,pred,{})
        scan.append(dict(gain=float(gain),fp=metrics["fp_per_spectrum"],recall=metrics["recall"]))
    legal=[row for row in scan if row["fp"]<=budget+1e-12]
    best=min(legal,key=lambda r:(-r["recall"],r["fp"],r["gain"])) if legal else min(scan,key=lambda r:(r["fp"],-r["recall"],r["gain"]))
    bank=Donors(data,rows,plan["arm"])
    state=dict(protocol="specbridge-v2-next",arm=plan["arm"],seed=data.seed,fold=-1,fit_rows=rows,
               fit_species=sorted(set(data.species)),amplitude=bank.fit_scale(),release_gain=best["gain"],
               calibration=dict(source="four held-out development folds",adapt_scope_species=88,
                                budget=budget,actual_fp=best["fp"],feasible=bool(legal),scan=scan))
    put_torch(ck,state)
    put_json(ck.with_name("deployment_amplitude.json"),state)
    put_npz(ck.with_name("amplitude_oof.npz"),dict(sample_id=data.ids,species=data.species,fold=data.folds,
            donor_id=donor_ids,raman_axis=data.axis,positive_amplitude_spectrum=unscaled))
    return ck


def fit(bundle,run,plan,device):
    seed=int(plan["seed"])
    data=Cohort(bundle,seed)
    rows=np.arange(len(data.ids))
    variant=plan.get("variant","registered")
    history=run/"main"/f"seed-{seed}"
    if variant in ("event_repair","guard_repair"):
        history=history/variant
    dest=run/"deployment"/f"seed-{seed}"/variant
    arm=plan["arm"]
    if arm in ("S0","S0p"):
        return fit_simple(data,plan,dest)
    cfg=SimpleNamespace(arm=arm,seed=seed,fold=-1,steps=400,device=device,variant=variant)
    parent=None
    held_bases=None
    if arm in ("S2","S3a","S3b","birth-off"):
        pcfg=copy.copy(cfg)
        pcfg.arm="S1b"
        parent=dest/"S1b/model.pt"
        train_scope(data,pcfg,rows,"S0p","off",parent,None)
    if arm in ("S3a","S3b"):
        held_bases=np.empty_like(data.raman)
        for fold in range(4):
            p=Predictor(data,torch.load(history/"S1b"/f"fold{fold}/model.pt",map_location="cpu",weights_only=False),device)
            held=np.flatnonzero(data.folds==fold)
            if set(p.state["fit_rows"]) != set(rows[data.folds!=fold]):
                raise ValueError("Wrong crossfit editor for all-species residuals")
            held_bases[held]=_plain_spectrum(p.model,p.prepare(held),device)
    birth={"S3a":"nmf","S3b":"lista"}.get(arm,"off")
    ck=dest/arm/"model.pt"
    train_scope(data,cfg,rows,{"S1a":"S0","S4":"S4"}.get(arm,"S0p"),birth,ck,parent,held_bases)
    return ck


def predict(bundle,ck,plan,ir_file,gate_path,out,b_file=None,device="cpu"):
    gate=json.loads(Path(gate_path).read_text(encoding="utf-8-sig"))
    if (gate.get("eligible_species",0)<10 or gate.get("targets_accessed") is not False
            or not gate.get("eligible_observation_ids")):
        raise ValueError("Independent metadata gate remains closed")
    if out.exists():
        raise FileExistsError(f"Predictions already sealed: {out}")
    d=Cohort(bundle,int(plan["seed"]))
    state=torch.load(ck,map_location="cpu",weights_only=False)
    if set(state["fit_rows"])!=set(range(len(d.ids))) or state["arm"]!=plan["arm"]:
        raise ValueError("Deployment requires the locked 88-species model")
    with np.load(ir_file,allow_pickle=False) as z:
        required={"sample_id","ir","ir_mask","ir_axis"}
        if set(z.files)!=required:
            raise ValueError("Expected only IR intensities, observed mask, axis and observation IDs")
        obs=z["sample_id"].astype(str)
        x,m=z["ir"],z["ir_mask"]
        if (not np.array_equal(z["ir_axis"],d.ir_axis) or x.shape!=(len(obs),1814) or m.shape!=x.shape or
                m.dtype!=np.bool_ or not np.isfinite(x[m]).all() or set(obs)!=set(gate["eligible_observation_ids"])
                or len(set(obs))!=len(obs) or set(obs)&set(d.ids)):
            raise ValueError("External IR identity, input scaling or mask mismatch")
    indices=np.arange(len(d.ids),len(d.ids)+len(obs))
    # Target arrays remain the original 160 training specimens. New rows have
    # exactly query IR and the frozen deployment-domain masks.
    extra=np.stack([distance(q,v,d.ir,d.ir_mask) for q,v in zip(x,m)])
    d.distance=np.vstack((d.distance,extra))
    d.ir=np.concatenate((d.ir,np.where(m,x,0.).astype("f")))
    d.ir_mask=np.concatenate((d.ir_mask,m))
    d.ids=np.concatenate((d.ids,obs))
    d.species=np.concatenate((d.species,np.repeat("__new_query__",len(obs))))
    d.folds=np.concatenate((d.folds,np.full(len(obs),-1)))
    if plan["arm"] in ("S0","S0p"):
        bank=Donors(d,state["fit_rows"],state["arm"])
        q=bank.prepare(indices,state["amplitude"])
        pred=state["release_gain"]*(q["residue"]+q["fill"]+q["parts"].sum(1))
        put_npz(out,dict(sample_id=obs,raman_axis=d.axis,pred=pred,donor_id=d.ids[q["donor_index"]]))
        put_json(out.with_suffix(".receipt.json"),dict(sealed=True,model=plan["arm"],eligible_species=gate["eligible_species"],
                 observations=len(obs),point=plan["point"],external_targets_accessed=False))
        return
    mix=float(plan.get("fusion",.05 if plan["arm"] in ("S2","S3a","S3b","S4","birth-off") else 0.))
    b=None
    if mix:
        if b_file is None:
            raise ValueError("Need independent IR-only all-training-species B spectra for this locked mixture")
        with np.load(b_file,allow_pickle=False) as bq:
            if (not np.array_equal(bq["sample_id"],obs) or not np.array_equal(bq["raman_axis"],d.axis)
                    or bq["pred"].shape!=(len(obs),625) or not np.isfinite(bq["pred"]).all()):
                raise ValueError("External B predictions do not match the observation roster")
            b=bq["pred"]
    predictor=Predictor(d,state,device)
    parts=[]
    with torch.no_grad():
        for start in range(0,len(indices),8):
            sl=slice(start,start+8)
            q=predictor.predict(indices[sl],fusion=mix,b_values=None if b is None else b[sl])
            comps={key:q[key].detach().cpu().numpy() for key in ("base","donor_prob","donor_cm","donor_parts",
                   "donor_valid","birth_prob","birth_cm","birth_parts","birth_valid","original_parts","gain")}
            comps["sample_id"]=obs[sl]
            parts.append(comps)
    arrays=adjust(join_parts(parts),(plan["donor_bias"],plan["birth_bias"]))
    threshold=lambda v: float("inf") if v in (None,"ALL_OFF","OFF") else float(v)
    pred=Composer(arrays).render(threshold(plan["td"]),threshold(plan["tb"]),
                                 utility_floor=plan.get("utility_floor",0.))
    put_npz(out,dict(sample_id=obs,raman_axis=d.axis,pred=pred))
    put_json(out.with_suffix(".receipt.json"),dict(sealed=True,model=plan["arm"],eligible_species=gate["eligible_species"],
             observations=len(obs),point=plan["point"],external_targets_accessed=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","predict"))
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    for field in ("checkpoint","ir","metadata-gate","out","b-predictions"):
        p.add_argument("--"+field,type=Path)
    a=p.parse_args()
    plan=read_plan(a.lock)
    if a.action=="fit":
        print(fit(a.bundle,a.run,plan,a.device))
    else:
        predict(a.bundle,a.checkpoint,plan,a.ir,a.metadata_gate,a.out,a.b_predictions,a.device)
