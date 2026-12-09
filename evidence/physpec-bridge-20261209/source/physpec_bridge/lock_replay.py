"""Replay training-only checkpoint, repair and role selection without mutating a formal run."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from specbridge_v2.scoring import Roster, write_json, write_table
from . import selection
from .simple_worker import ARMS


class InnerRoster:
    """Use the registered inner-only retrieval and omit the outer scoring assets entirely."""
    def __init__(self, bundle):
        path=Path(bundle)/"dec07audit/work/s0-v32-20261202/SpectroGen_S0/train_with_source_params.npz"
        with np.load(path,allow_pickle=False) as data:
            if set(data["split"])!={"train"}:raise ValueError("Training-input contract changed")
            self.ids,self.species,self.folds=[data[k] for k in ("sample_id","species","fold")]
            self.table={k:data[k] for k in ("raman","raman_mask")}
        self.lookup={s:i for i,s in enumerate(self.ids)}
        if len(self.lookup)!=160 or len(set(self.species))!=88:raise ValueError("Bad training-only roster")

    indices=Roster.indices

    def ranks(self, indices, pred, inner=False):
        if not inner:raise ValueError("Outer retrieval is forbidden in lock replay")
        return Roster.ranks(self,indices,pred,inner=True)


def staging(formal,work,roster):
    src=formal/"training/seed-2026"
    dst=work/"training/seed-2026"
    def stage(file):
        dest=dst/file.relative_to(src)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(file,dest)
    for arm in ARMS:
        for f in range(4):
            for j in range(3):
                path=src/arm/f"fold{f}"/f"inner_{j}/inner_species.csv"
                x=pd.read_csv(path)
                if len(x)!=22 or set(x.species) & set(roster.species[roster.folds==f]):
                    raise ValueError(f"Simple candidate outside its own training side: {path}")
                stage(path)
    checks=[]
    for target in sorted(src.iterdir()):
        if target.name in ARMS or not target.name.startswith(("PhyPeak-Net_","PeakAct-Attn_","linear_","prior_")):continue
        if "_no_harmonic" in target.name:continue  # locked ablation runs after representative selection
        for f in range(4):
            root=target/f"fold{f}"
            original=json.loads((root/"selected.json").read_text(encoding="utf8"))
            stage(root/"selected.json")
            orig_rows=root/"selected_inner_species.csv"
            stage(orig_rows)
            for j in range(3):
                scope=root/f"inner_{j}"
                grid=pd.read_csv(scope/"checkpoints.csv")
                stage(scope/"checkpoints.csv")
                for step in sorted(set(grid.step.astype(int))):
                    directory=scope/f"eval{step}"
                    saved=directory/"heldout.npz"
                    with np.load(saved,allow_pickle=False) as z:
                        ix=roster.indices(z["sample_id"])
                        legal_species=set(roster.species[ix])
                        if (np.any(roster.folds[ix]==f) or len(legal_species)!=22 or
                                not np.array_equal(z["row"],ix) or z["pred"].shape!=(len(ix),625) or
                                set(grid.loc[grid.step==step,"species"])!=legal_species):
                            raise ValueError(f"Illegal inner roster: {saved}")
                    stage(saved)
                    if target.name=="PhyPeak-Net_S0p_B10_full" and f==0 and step==int(original["step"]):
                        stage(directory/"repair_evidence.csv")
                    checks.append(dict(arm=target.name,fold=f,inner=j,checkpoint_step=step,
                                       n_species=len(legal_species),n_specimens=len(ix)))
    return pd.DataFrame(checks)


def compare_tables(formal,work,name,keys):
    tables=[pd.read_csv(p/name,float_precision="round_trip").set_index(keys,verify_integrity=True).sort_index()
            for p in (formal,work)]
    old,new=tables
    if not old.index.equals(new.index):raise ValueError("Changed rows: "+name)
    rows=[]
    numeric=("Q","rmse","macro_f1","actual_fp","top1","recall","trainable_params")
    for key in old.index:
        k=key if isinstance(key,tuple) else (key,)
        tag=dict(zip(keys,k))
        for col in numeric:
            a,b=old.loc[key,col],new.loc[key,col]
            if pd.isna(a)!=pd.isna(b):raise ValueError("Mismatched NaN in "+name+"/"+col)
            rows.append(dict(table=name,**tag,field=col,formal=a,replayed=b,abs_diff=abs(a-b)))
    ids=["arm"] if "arm" not in keys else []
    return rows,all(old[c].equals(new[c]) for c in ids+["feasible"])


def no_refit(run,bundle,changes,device):
    if changes:raise RuntimeError("Changed checkpoint detected: "+repr(changes))


def verify(formal, bundle, output):
    formal=Path(formal).resolve()
    output=Path(output).resolve()
    if output!=formal/"engineering/lock_replay":raise ValueError("Use the dedicated engineering evidence directory")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or torch.cuda.is_available():
        raise RuntimeError("Lock replay must run with no visible GPU")
    output.mkdir(parents=True,exist_ok=True)
    roster=InnerRoster(bundle)
    load=lambda p:json.loads(p.read_text(encoding="utf-8-sig"))
    with tempfile.TemporaryDirectory(prefix="audit-",dir=output) as tmp:
        work=Path(tmp)/formal.name
        evidence=staging(formal,work,roster)
        write_table(output/"inner_roster.csv",evidence)
        with patch("specbridge_v2.scoring.Roster",return_value=roster),patch.object(selection,"reconcile_changed_steps",no_refit):
            changed=selection.refresh_inner_ranks(bundle,work)
            steps=[]
            for receipt in sorted((work/"training/seed-2026").glob("*/fold*/inner_retrieval_replay.json")):
                arm=receipt.parent.parent.name
                fold=int(receipt.parent.name[4:])
                steps.append(dict(arm=arm,fold=fold,**load(receipt)))
            write_table(output/"checkpoint_replay.csv",steps)
            if changed:
                write_json(output/"lock_comparison.json",dict(status="checkpoint_changed",changes=changed,
                           cpu_only=True,retraining_steps=0))
                print(json.dumps(changed),flush=True)
                return 2
            # The already audited Top-1 table is now the authoritative training-only input in this copy.
            with patch.object(selection,"refresh_inner_ranks",return_value=[]):
                lock=selection.select_representatives(work,bundle,"cpu")
        official=load(formal/"lock_physpec.json")
        policy=load(work/"scientific_repair.json")
        old_policy=load(formal/"scientific_repair.json")
        comparisons=[]
        per_group=[]
        for old,new in zip(old_policy["groups"],policy["groups"]):
            for field in sorted(old.keys() & new.keys()):
                a,b=old[field],new[field]
                if isinstance(a,(float,int)) and not isinstance(a,bool) and b is not None:
                    per_group.append(dict(group=new["group"],field=field,formal=a,replayed=b,abs_diff=abs(a-b)))
        write_table(output/"repair_field_differences.csv",per_group)
        matches=[]
        for file,keys in [("representative_selection.csv",["family","arm"]),("representative_selection_per_fold.csv",["family","outer_fit_fold"])]:
            differences,match=compare_tables(formal,work,file,keys)
            comparisons+=differences
            matches.append(match)
        numeric=pd.DataFrame(comparisons)
        write_table(output/"selection_field_differences.csv",numeric)
        for name in ("lock_physpec.json","scientific_repair.json","representative_selection.csv","representative_selection_per_fold.csv"):
            shutil.copyfile(work/name,output/("replayed_"+name))
        pairs={}
        for key in ("neural","simple"):
            pairs[key]={"formal_arm":official[key]["arm"],"replayed_arm":lock[key]["arm"],
                        "formal_Q":official[key]["Q"],"replayed_Q":lock[key]["Q"]}
        registered=official["scientific_repair"]==old_policy["repair"]==policy["repair"]==lock["scientific_repair"]
        same=(registered and all(matches) and all(v["formal_arm"]==v["replayed_arm"] for v in pairs.values()))
        stats=dict(status="same_selection" if same else "selection_changed",retraining_steps=0,cpu_only=True,
                   inputs="2026 inner training holdouts only; per-fold outer scoring excluded",
                   repair=policy["repair"],formal_repair=old_policy["repair"],repair_exact_gains=[g["exact_species_equal_gain"] for g in policy["groups"]],
                   formal_repair_condition_flags=[[g["improved"],g["collapsed"]] for g in old_policy["groups"]],
                   replayed_repair_condition_flags=[[g["improved"],g["collapsed"]] for g in policy["groups"]],
                   max_abs_repair_scalar_difference=max(r["abs_diff"] for r in per_group),
                   selected_fold_checkpoints=len(steps),changed_checkpoints=len(changed),inner_holdout_step_records=len(evidence),
                   representatives=pairs,per_fold_representatives_match=matches[1],fields_compared=list(numeric.field.unique()),
                   max_abs_selection_field_difference=float(numeric.abs_diff.max()),
                   max_abs_selection_Q_difference=float(numeric[numeric.field=="Q"].abs_diff.max()),
                   inner_B10_and_LP10_scope="identical training-only low-pass background when inner B unavailable; registered arm name breaks exact tie")
        write_json(output/"lock_comparison.json",stats)
        print(json.dumps(stats),flush=True)
        return 0 if same else 3


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("run","bundle","out"):p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    raise SystemExit(verify(args.run,args.bundle,args.out))
