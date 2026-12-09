"""Prepare and run the approved PhySpec-Bridge experiment."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from specbridge_v2.scoring import Roster, write_json, write_table


ROOT = Path(__file__).resolve().parents[1]
ARM_MODELS = [("PhyPeak-Net", "S0p_B10"), ("PhyPeak-Net", "S4_B10"), ("PeakAct-Attn", "S0p_B10")]


def locations(run_id):
    out = Path(os.environ.get("PHYSPEC_OUTPUT", ROOT/"temp/PhySpec-Bridge-final"))
    archive = Path(os.environ.get("PHYSPEC_ARCHIVE", ROOT/"temp/SpecBridge-V2-next/sbv2-next-20261209"))
    bundle = Path(os.environ.get("SBX_BUNDLE", ROOT/"work/specbridgex_s1_inputs"))
    return out/run_id, archive, bundle


def prepare(config, run, archive, bundle):
    from specbridge_v2.data import Cohort
    cfg = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
    if cfg["schema_version"] != "1.1" or cfg["calibration"]["feasible_order"][:2] != ["Q_desc","macro_recall_desc"]:
        raise ValueError("The Q-first protocol 1.1 is required")
    run.mkdir(parents=True, exist_ok=True)
    contract = run/"scientific_config.json"
    import copy
    serial=copy.deepcopy(cfg)
    serial["calibration"]["tau_grid"]["endpoints"] = [0.0,"ALL_OFF"]
    if contract.exists() and json.loads(contract.read_text(encoding="utf8")) != serial:
        raise ValueError("Existing run used a different scientific configuration")
    write_json(contract, serial)
    mapping = os.environ.get("SPB_V2_BASELINES")
    if not mapping:
        mapping = str(run/"baseline_paths.json")
        directory = archive/"provenance/frozen_baselines"
        paths = {str(s):{k:str(p.resolve()) for k in ("b","bg","b200plus50")
                     for p in [directory/f"seed-{s}"/(k+".npz")] if p.is_file()} for s in (2026,2027,2028)}
        write_json(Path(mapping),paths)
    baselines = json.loads(Path(mapping).read_text(encoding="utf-8-sig"))
    r = Roster(bundle)
    for seed in (2026,2027,2028):
        data = Cohort(bundle,seed,mapping)
        if not np.array_equal(r.ids,data.ids) or not np.array_equal(r.halves,data.halves):
            raise ValueError("Frozen release roster mismatch")
        bg = baselines[str(seed)].get("bg")
        with np.load(bg,allow_pickle=False) as z:
            idx = r.indices(z["sample_id"])
            if not np.array_equal(z["fold"],r.folds[idx]) or not np.array_equal(z["species"],r.species[idx]):
                raise ValueError("B_G and stage roster mismatch")
    for f in range(4):
        train = set(r.species[r.folds!=f])
        halves = [set(r.species[(r.folds==f)&(r.halves==h)]) for h in (0,1)]
        if len(train)!=66 or [len(i) for i in halves]!=[11,11] or halves[0]&halves[1] or train&set.union(*halves):
            raise ValueError("Outer fold or 11/11 isolation failure")
    arm_rows = [dict(model=m,foundation=b,query=q,lane="gpu") for q in ("full","none") for m,b in ARM_MODELS]
    arm_rows += [dict(model=m,foundation="",query="full",lane="cpu" if m=="PLS2" else "gpu") for m in cfg["baselines"] if m!="dl_training"]
    arm_rows += [dict(model=m,foundation=f,query="fixed",lane="cpu") for f in ("S0p_B10","S4_B10") for m in ("identity","prior","linear_l2","LP10","matched_M3","matched_equal","matched_pure_donor")]
    arm_rows += [dict(model=x,foundation="",query="fixed",lane="cpu") for x in ("B","B_G","B200plus50","S0","S0p","S4_neural_legacy")]
    write_table(run/"registered_arms.csv",arm_rows)
    c = cfg["calibration"]
    slots = ["zero"] + [str(q) for q in c["tau_grid"]["positive_u_quantiles"]] + ["ALL_OFF"]
    grid = [dict(point=pt,c_base=cb,w_mse=w,slot=i,quantile=q,K=3) for pt in c["budgets"]
            for cb in c["c_base"] for w in c["w_mse"] for i,q in enumerate(slots)]
    if len(grid)!=192:
        raise ValueError("Expected 96 nominal points per budget")
    write_table(run/"registered_slots.csv",grid)
    write_json(run/"statistical_families.json",cfg["statistics"])
    write_json(run/"prepared.json",dict(run=run.name,schema="1.1",n_species=88,n_specimens=160,three_seeds_verified=True,
                                       archived_baselines=baselines, slots_per_budget=96, target_access_external=False))
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","sprint"])
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--seed",type=int,default=2026)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args()
    if a.run_id != "physpec-final-11":
        parser.error("This execution is registered as physpec-final-11")
    run, archive, bundle = locations(a.run_id)
    config=prepare(a.config,run,archive,bundle)
    if a.action=="prepare":
        print("PREPARED", run, flush=True)
        return
    from .scheduler import sprint
    sprint(run,archive,bundle,config,a.seed,a.device)


if __name__=="__main__":
    main()
