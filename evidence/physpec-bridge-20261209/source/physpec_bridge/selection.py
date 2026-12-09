"""Single training-only repair and training-side locks; no outer release files are read."""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd

from specbridge_v2.scoring import write_json,write_table
from .calibration import choose_checkpoint,composite
from .simple_worker import ARMS
from .models import ActionNetwork


def refresh_inner_ranks(bundle,run,arm=None,folds=range(4)):
    """Recompute per-species retrieval strictly inside each saved training holdout."""
    from specbridge_v2.scoring import Roster
    run=Path(run)
    bundle=bundle or os.environ.get("SBX_BUNDLE") or Path(__file__).resolve().parents[1]/"work/specbridgex_s1_inputs"
    roster=Roster(bundle)
    train=run/"training/seed-2026"
    targets=[train/arm] if arm else [p for p in sorted(train.glob("*")) if
                    p.name.startswith(("PhyPeak-Net","PeakAct-Attn","prior_","linear_"))]
    changed=[]
    for target in targets:
        for f in folds:
            root=target/f"fold{f}"
            selected_path=root/"selected.json"
            if not selected_path.exists(): continue
            original=json.loads(selected_path.read_text(encoding="utf8"))
            if "frozen_step_source" in original: continue
            data=[]
            repaired=False
            for j in range(3):
                loc=root/f"inner_{j}"
                path=loc/"checkpoints.csv"
                table=pd.read_csv(path)
                newtable=table.copy()
                for step in sorted(set(table.step)):
                    with np.load(loc/f"eval{int(step)}"/"heldout.npz",allow_pickle=False) as saved:
                        ids=roster.indices(saved["sample_id"])
                        if not np.array_equal(ids,saved["row"]) or np.any(roster.folds[ids]==f):
                            raise ValueError("Inner rank recalculation crossed its outer training boundary")
                        ranks,_=roster.ranks(ids,saved["pred"],inner=True)
                    group=table.step==step
                    if set(table.loc[group,"species"])!=set(roster.species[ids]):
                        raise ValueError("Inner retrieval species identity mismatch")
                    newtable.loc[group,"top1"]=(table.loc[group,"species"].map(ranks.groupby("species").top1.mean())
                                                if len(ranks) else np.nan)
                if not np.allclose(table.top1,newtable.top1,equal_nan=True,rtol=0,atol=1e-14):
                    write_table(path,newtable)
                    repaired=True
                data.append(newtable)
            all_steps=pd.concat(data,ignore_index=True)
            actual,feasible=choose_checkpoint(all_steps)
            previous=int(original["step"])
            if actual!=previous:
                changed.append(dict(arm=target.name,fold=int(f),old_step=previous,new_step=actual))
            else:
                subset=all_steps.loc[all_steps.step==actual]
                selected_rows=root/"selected_inner_species.csv"
                stored=pd.read_csv(selected_rows)
                cols=["scope","species"]
                lhs=stored.sort_values(cols).top1
                rhs=subset.sort_values(cols).top1
                if not np.allclose(lhs,rhs,equal_nan=True,rtol=0,atol=1e-14):
                    write_table(selected_rows,subset)
            write_json(root/"inner_retrieval_replay.json",dict(
                source="legal per-group saved heldout.npz, species-specific retrieval fractions",
                old_selected_step=previous,replayed_selected_step=actual,
                refit_required=actual!=previous,fit_budget_compliant=feasible))
    return changed


def reconcile_changed_steps(run,bundle,rows,device="cuda:0"):
    if not rows:
        return
    from .train_worker import Study
    from .report_arm import report_arm
    run=Path(run)
    bundle=bundle or os.environ.get("SBX_BUNDLE") or Path(__file__).resolve().parents[1]/"work/specbridgex_s1_inputs"
    affected=set()
    for change in rows:
        name,fold=change["arm"],change["fold"]
        base=next(b for b in ("S0p_B10","S4_B10") if "_"+b+"_" in name)
        model,tail=name.split("_"+base+"_")
        query=tail.split("_")[0]
        repair=next((v for v in ("reserve2","cross050") if name.endswith(v)),"original")
        args=SimpleNamespace(bundle=bundle,run=run,seed=2026,device=device,query=query,foundation=base,
                             model=model,repair=repair,no_harmonic=False)
        source=run/"releases/seed-2026"/name/f"fold{fold}"
        audit=run/"engineering"/"per_species_retrieval"/name/f"fold{fold}"
        audit.mkdir(parents=True,exist_ok=True)
        if source.is_dir() and not (audit/"prior_release").exists():
            shutil.copytree(source,audit/"prior_release")
        write_json(audit/"checkpoint_change.json",change)
        Study(args).fold(fold,force=True)
        affected.add(name)
    for name in affected:
        if all((run/"releases/seed-2026"/name/f"fold{f}/complete.json").exists() for f in range(4)):
            report_arm(bundle,run,name,2026)


def science_repair(run,bundle=None,device="cuda:0"):
    run=Path(run)
    root=run/"training/seed-2026/PhyPeak-Net_S0p_B10_full/fold0"
    changed=refresh_inner_ranks(bundle,run,"PhyPeak-Net_S0p_B10_full",folds=[0])
    reconcile_changed_steps(run,bundle,changed,device)
    selected=json.loads((root/"selected.json").read_text(encoding="utf8"))["step"]
    groups=[]
    for k in range(3):
        path=root/f"inner_{k}"/f"eval{selected}"/"repair_evidence.csv"
        x=pd.read_csv(path)
        if set(x.scope)!={f"inner_{k}"} or x.sample_id.duplicated().any():
            raise ValueError("Invalid repair eligibility roster")
        reach=x.groupby("species")[["useful_one","useful_two"]].mean().mean()
        exact_gain=sum((Fraction(int(rows.useful_two.sum())-int(rows.useful_one.sum()),len(rows))
                        for _,rows in x.groupby("species")),Fraction())/x.species.nunique()
        qualified=x[x.qualified].copy()
        if len(qualified):
            modal=qualified.component.value_counts()
            share=float(modal.iloc[0]/len(qualified))
            component=int(min(modal[modal==modal.iloc[0]].index))
            util=qualified.groupby("species")[["first_utility","prior_first_utility"]].mean().mean()
            first=float(util.first_utility); prior=float(util.prior_first_utility)
        else:
            share,first,prior=0.,None,None
            component=None
        groups.append(dict(group=k,n=len(x),species=x.species.nunique(),qualified=len(qualified),
                       reachable_reserve1=float(reach.useful_one),reachable_reserve2=float(reach.useful_two),
                       exact_species_equal_gain=str(exact_gain),improved=bool(exact_gain>0),
                       mode_component=component,mode_share_of_qualified=share,first_utility=first,prior_utility=prior,
                       collapsed=bool(share>.5 and first is not None and first<=prior)))
    if sum(g["improved"] for g in groups)>=2:
        policy="reserve2"
    elif sum(g["collapsed"] for g in groups)>=2:
        policy="cross050"
    else:
        policy="original"
    write_json(run/"scientific_repair.json",dict(scope="seed2026/fold0/S0p/full/fp130",selected_step=selected,
                         qualified_definition="at least one deployable atom under the frozen context",
                         prior_comparison="true utility of the first candidate ranked by the training-only prior",
                         repair=policy,groups=groups,changes=int(policy!="original"),
                         applies_to=["PhyPeak-Net_S0p_B10","PhyPeak-Net_S4_B10"] if policy!="original" else [],
                         other_folds_interpretation="development_exploratory" if policy!="original" else "registered"))
    return policy


def _simple_records(root):
    pieces=[]
    for f in range(4):
        for g in range(3):
            path=root/f"fold{f}"/f"inner_{g}"/"inner_species.csv"
            frame=pd.read_csv(path)
            frame["outer_fit_fold"]=f
            pieces.append(frame)
    return pd.concat(pieces,ignore_index=True)


def _neural_records(root):
    pieces=[]
    for f in range(4):
        path=root/f"fold{f}"/"selected_inner_species.csv"
        frame=pd.read_csv(path)
        frame["outer_fit_fold"]=f
        pieces.append(frame)
    return pd.concat(pieces,ignore_index=True)


def rank_family(candidates):
    ok=[row for row in candidates if row["feasible"]]
    top1_legal=all(row["top1"] is not None for row in candidates)
    eligible=ok or candidates
    def order(r):
        return (*(() if ok else (r["actual_fp"],)),-r["Q"],r["actual_fp"],
                -r["top1"] if top1_legal else 0.,r["trainable_params"],r["arm"])
    return min(eligible,key=order)


def select_representatives(run,bundle=None,device="cuda:0"):
    run=Path(run)
    changed=refresh_inner_ranks(bundle,run)
    reconcile_changed_steps(run,bundle,changed,device)
    network=[(m,b,"original") for m,b in (("PhyPeak-Net","S0p_B10"),("PhyPeak-Net","S4_B10"),
                                           ("PeakAct-Attn","S0p_B10"))]
    policy=science_repair(run,bundle,device)
    if policy!="original":
        network.extend(("PhyPeak-Net",base,policy) for base in ("S0p_B10","S4_B10"))
    roots=run/"training"/"seed-2026"
    items=[]
    for m,b,repair in network:
        arm=f"{m}_{b}_full"+("" if repair=="original" else "_"+repair)
        parameters=sum(p.numel() for p in ActionNetwork(m).parameters() if p.requires_grad)
        items.append((dict(arm=arm,family="neural",model=m,foundation=b,repair=repair,
                      trainable_params=parameters),_neural_records(roots/arm)))
    for arm in ARMS:
        items.append((dict(arm=arm,family="simple",model=arm,foundation=arm,repair="original",trainable_params=0),
                      _simple_records(roots/arm)))
    ranking=[]
    inner=[]
    for row,table in items:
        for f in range(4):
            group=table[table.outer_fit_fold==f]
            if group.species.nunique()!=66 or group.species.duplicated().any():
                raise ValueError(f"{row['arm']} fold {f}: incomplete/duplicated inner records")
        pooled=table.groupby("species")[["rmse","macro_f1","actual_fp","top1","recall"]].mean()
        if len(pooled)!=88:
            raise ValueError("Training-side representative lock must cover 88 distinct species")
        metrics=pooled.mean().to_dict()
        metrics["top1"]=float(metrics["top1"]) if np.isfinite(metrics["top1"]) else None
        row=dict(**row,**metrics,Q=composite(metrics),feasible=bool(metrics["actual_fp"]<=1.30))
        ranking.append(row)
        for f in range(4):
            data=table[table.outer_fit_fold==f][["rmse","macro_f1","actual_fp","top1","recall"]].mean().to_dict()
            data["top1"]=float(data["top1"]) if np.isfinite(data["top1"]) else None
            inner.append(dict(**{k:row[k] for k in ["arm","family","trainable_params"]},**data,Q=composite(data),
                            outer_fit_fold=f,feasible=bool(data["actual_fp"]<=1.3)))
    by_fold=[]
    for family in ("neural","simple"):
        for f in range(4):
            by_fold.append(rank_family([r for r in inner if r["family"]==family and r["outer_fit_fold"]==f]))
    neural,simple=[rank_family([r for r in ranking if r["family"]==which]) for which in ("neural","simple")]
    write_table(run/"representative_selection.csv",ranking)
    write_table(run/"representative_selection_per_fold.csv",by_fold)
    lock=dict(schema="physp-1.1",run_id=run.name,seed=2026,primary="fp130",secondary="fp100",
              selection_scope="three training-side holdouts per outer fold, averaged per species",
              scientific_repair=policy,neural_arm=neural["arm"],simple_arm=simple["arm"],
              neural=neural,simple=simple,deployment=dict(arm=neural["arm"],model=neural["model"],
                            foundation=neural["foundation"],repair=neural["repair"],seed=2026,
                            fit_species=88,external_adaptation=False,lock="post-development"),
              no_query_arm=neural["arm"].replace("_full","_none"),matched_seeds=[2026,2027,2028],
              families=dict(primary=["RMSE vs B","F1 vs B","RMSE vs B_G","F1 vs B_G"],
                          holm=["RMSE vs same c,g off","F1 vs same c,g off",
                                "RMSE vs no query","F1 vs no query"],
                          descriptive=["c=1 same g","simple","harmonic ablation","panorama"]))
    write_json(run/"lock_physpec.json",lock)
    return lock


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["repair","lock","inner-ranks"])
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--bundle",type=Path)
    p.add_argument("--arm")
    a=p.parse_args()
    if a.stage=="repair": result=science_repair(a.run,a.bundle)
    elif a.stage=="inner-ranks": result=refresh_inner_ranks(a.bundle,a.run,a.arm)
    else: result=select_representatives(a.run,a.bundle)
    print(result,flush=True)
