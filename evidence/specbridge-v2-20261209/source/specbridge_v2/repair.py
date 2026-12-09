"""One preregistered decision from fold 0 training-species evidence only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .train import put_json


def inner_reports(run,arm):
    root=run/"reports"/"seed-2026"/arm/"fold0"
    rows=[]
    for j in range(3):
        with (root/f"inner_{j}.csv").open(encoding="utf-8-sig",newline="") as stream:
            selected=[r for r in csv.DictReader(stream) if r["point"]=="fp130"]
        if len(selected)!=1:
            raise ValueError(f"Expected one preregistered fp130 summary for {arm} inner {j}")
        rows.append(selected[0])
    return rows


def number(row,key):
    try:
        return float(row[key])
    except (TypeError,ValueError):
        return np.nan


def trigger(run):
    run=Path(run)
    destination=run/"repair.json"
    if destination.exists():
        return json.loads(destination.read_text(encoding="utf8"))
    s1=inner_reports(run,"S1b")
    proofs=[]
    near=[]
    guard=[]
    for j,row in enumerate(s1):
        state=torch.load(run/"main/seed-2026/S1b/fold0"/f"inner_{j}/model.pt",map_location="cpu",weights_only=False)
        gradient=float(state["training"][0]["event_grad_step1"])
        nearly=number(row,"near_identity")>=.95 and number(row,"actual_fp")>=number(row,"baseline_fp")
        guard_fail=(number(row,"rmse")<number(row,"baseline_rmse") and
                    number(row,"top1")<=number(row,"baseline_top1")-.02+1e-12)
        near.append(bool(nearly and np.isfinite(gradient) and gradient>0))
        guard.append(bool(guard_fail))
        proofs.append(dict(arm="S1b",inner=j,near_identity=number(row,"near_identity"),
                           fp_delta=number(row,"actual_fp")-number(row,"baseline_fp"),
                           rmse_delta=number(row,"rmse")-number(row,"baseline_rmse"),
                           rank_delta=number(row,"top1")-number(row,"baseline_top1"),
                           effective_event_gradient=gradient))
    choice,arm=None,None
    if sum(near)>=2:
        choice,arm="event_repair","S1b"
    elif sum(guard)>=2:
        choice,arm="guard_repair","S1b"
    else:
        offs=inner_reports(run,"birth-off")
        for candidate in ("S3a","S3b"):
            flags=[]
            for j,(on,off) in enumerate(zip(inner_reports(run,candidate),offs)):
                # Both deltas share a named, common same-donor baseline.
                if "tp" in on and "tp" in off:
                    delta=number(on,"tp")-number(off,"tp")
                else:
                    delta=number(on,"delta_tp")-number(off,"delta_tp")
                flag=delta>0 and number(on,"actual_fp")>1.3+1e-12
                flags.append(bool(flag))
                proofs.append(dict(arm=candidate,inner=j,net_tp_vs_equal_step_off=delta,
                                   actual_fp=number(on,"actual_fp"),over_budget=number(on,"actual_fp")>1.3))
            if sum(flags)>=2:
                choice,arm="swap_repair",candidate
                break
    record=dict(version=1,seed=2026,fold=0,point="fp130",source="66 training species / 3 inner groups",
                triggered=choice is not None,variant=choice,arm=arm,proof=proofs,
                action={"event_repair":"event BCE .10 -> .20 only",
                        "guard_repair":"donor angle .02 -> .04 only",
                        "swap_repair":"exchange utility above fit-only positive utility median; empty -> donor-only",
                        None:"registered configuration retained"}[choice],
                preserves_registered=True,max_scientific_changes=1)
    # Preserve missing retrieval as an explicit null rather than nonstandard JSON NaN.
    for row in proofs:
        for key,value in list(row.items()):
            if isinstance(value,(np.floating,float)) and not np.isfinite(value):
                row[key]=None
    put_json(destination,record)
    return record


def exchange_floor(data):
    """Positive anticipated utility of a competing replacement on training predictions."""
    positives=[]
    for i in range(len(data["sample_id"])):
        d=np.flatnonzero(data["donor_valid"][i])
        b=np.flatnonzero(data["birth_valid"][i] & (data["birth_cm"][i]>=374))
        for j in b:
            close=d[abs(data["donor_cm"][i,d]-data["birth_cm"][i,j])<=8.]
            if len(close)==1:
                u=data["birth_prob"][i,j]-data["donor_prob"][i,close[0]]
                if u>0:
                    positives.append(float(u))
    return float(np.median(positives)) if positives else None


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--bundle",type=Path)
    print(json.dumps(trigger(parser.parse_args().run),ensure_ascii=False,indent=2))
