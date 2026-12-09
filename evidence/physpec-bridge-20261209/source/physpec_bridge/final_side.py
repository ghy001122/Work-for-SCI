"""Verify frozen assets and finish release-side audits under the main single-GPU lock."""
import argparse
import datetime as dt
import fcntl
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from specbridge_v2.scoring import write_json, write_table
from .efficiency import Benchmark, FrozenRaster, frozen_checkpoint


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def verify_raster(bundle,run):
    from specbridge_v2.data import Cohort
    data=Cohort(bundle,2026)
    sys.path.insert(0,str(data.kit))
    from stage0_gpu import COUNTS, COMMIT, CODEC_VERSION
    out=[]
    for fold in (None,0):
        fit=np.arange(len(data.ids)) if fold is None else np.flatnonzero(data.folds!=fold)
        for name in ("B","BG"):
            checkpoint=frozen_checkpoint(bundle,name,2026,fold)
            rec=json.loads((checkpoint.parents[1]/"run.json").read_text())
            assert set(rec["train_ids"])==set(data.ids[fit])
            assert rec["source_commit"]==COMMIT and rec["codec_version"]==CODEC_VERSION["stripe"]
            assert rec["variant"]==name and rec["parameters"]==COUNTS[name]
            if fold is None:
                frozen=json.loads((checkpoint.parents[1]/"frozen.json").read_text())
                assert len(frozen["train_species"])==88 and set(frozen["train_species"])==set(data.species)
                assert set(frozen["train_ids"])==set(data.ids) and frozen["checkpoint"]=="epoch_200/model.pth"
                assert np.array_equal(frozen["raman_axis"],data.axis) and np.array_equal(frozen["ir_axis"],data.ir_axis)
            opts=dict(map_location="meta")
            signature=inspect.signature(torch.load).parameters
            if "weights_only" in signature:opts["weights_only"]=True
            if "mmap" in signature:opts["mmap"]=True
            state=torch.load(checkpoint,**opts)
            params=sum(v.numel() for k,v in state.items() if not k.endswith(("running_mean","running_var","num_batches_tracked")))
            if params!=COUNTS[name]:
                raise ValueError(f"{name} checkpoint tensor count disagrees with registered architecture")
            out.append(dict(arm=name,fold="full88" if fold is None else fold,fit_species=len(set(data.species[fit])),
                            fit_specimens=len(fit),checkpoint=str(checkpoint),tensor_parameters=params,seed=2026,
                            codec=rec["codec_version"],state="verified_checkpoint_roster_and_shape",source_commit=COMMIT))
    write_table(run/"final_side/frozen_weight_receipts.csv",out)


def verify_history(archive,run):
    aux=archive/"aux/seed-2026"
    sources={
        "CRD34":aux/"theory/crd_groups.csv","five_window_policies":aux/"observations/window_paired.csv",
        "risk_AURC":aux/"observations/risk_aurc.csv","paired_learning_curve":archive/"reports/paired_data_curve.csv",
        "Pure-1D-Phys+B-PhysEvo-V2":aux/"surgery-points/surgery_endpoint_table.csv"}
    rows=[]
    fallback=Path(__file__).resolve().parents[1]/"verified_prior"
    replacements={"paired_learning_curve":fallback/"paired_14_to_120/paired_data_curve.csv",
                  "Pure-1D-Phys+B-PhysEvo-V2":fallback/"Pure-1D-Phys_and_B-PhysEvo-V2/surgery_endpoint_table.csv"}
    for name,file in sources.items():
        provenance="previous_instance_run"
        if not file.is_file() and name in replacements and replacements[name].is_file():
            file=replacements[name]
            provenance="verified_local_V2_archive_import"
        if not file.is_file():
            rows.append(dict(branch=name,source=str(file),status="not_available_on_instance"))
            continue
        table=pd.read_csv(file)
        if name=="CRD34":
            accepted=table[table.status=="accepted"]
            if len(accepted)!=34:raise ValueError("Historical admitted CRD roster changed")
            outcome=dict(accepted_materials=len(accepted),chemical_families=int(accepted.chemical_family.nunique()))
        elif name=="five_window_policies":
            identities=set(table.candidate)|set(table.reference)
            outcome=dict(policies=sorted(identities),missing_fractions=sorted(table.fraction.unique().tolist()))
        elif name=="risk_AURC":
            outcome=dict(proxies=sorted(set(table.proxy)),metrics=["partial_AURC","delta_from_frozen"])
        elif name=="paired_learning_curve":
            outcome=dict(pair_counts=sorted(table.pairs_per_training_fold.unique().tolist()),arms=sorted(set(table.arm)))
            if not {14,40,80,120}<=set(outcome["pair_counts"]):raise ValueError("Missing frozen sample-size endpoint")
        else:
            outcome=dict(arms=sorted(set(table.arm)),points=sorted(set(table.point_kind)),frozen_macro_RMSE=table.rmse.tolist())
        rows.append(dict(branch=name,source=str(file),status="verified_frozen_readout",provenance=provenance,
                         evidence=json.dumps(outcome,sort_keys=True),entries=len(table)))
    write_table(run/"final_side/frozen_branch_receipts.csv",rows)


def replay_all_species_rasters(bundle,run,device):
    """Live reread of archived IR-only development predictions from both 88-species nets."""
    from specbridge_v2.data import Cohort
    from .geometry import IR,RAMAN
    data=Cohort(bundle,2026)
    with np.load(data.kit/"dev_ir_with_source_params.npz",allow_pickle=False) as z:
        # Do not request or deserialize any target Raman field.
        ids=z["sample_id"]
        x,m,src=z["ir"],z["ir_mask"],z["src_params_raw"]
        if not np.array_equal(z["ir_axis"],IR) or set(ids)&set(data.ids):
            raise ValueError("Archived development IR roster differs from the original split")
    out=[]
    for variant in ("B","BG"):
        ck=frozen_checkpoint(bundle,variant,2026,None)
        model=FrozenRaster(data.kit,ck,variant,device)
        archived=ck.parents[3]/(variant+"_dev.npz")
        with np.load(archived,allow_pickle=False) as z:
            order={key:i for i,key in enumerate(z["sample_id"])}
            if set(order)!=set(ids) or not np.array_equal(z["raman_axis"],RAMAN):
                raise ValueError("Frozen regression fixture has different IR identities or output grid")
            reference=z["pred"][[order[s] for s in ids]]
        pred=np.stack([model(x[k],m[k],src[k],s) for k,s in enumerate(ids)])
        np.testing.assert_allclose(pred,reference,rtol=1e-5,atol=1e-5)
        for i,s in enumerate(ids):
            out.append(dict(variant=variant,seed=2026,sample_id=s,training_species=88,
                            cohort="previous_development_IR_only",bins=625,external_Raman_access=False,
                            max_abs_error=float(np.max(abs(pred[i]-reference[i])))))
        del model
        torch.cuda.empty_cache()
    write_table(run/"final_side/full88_ir_only_replay.csv",out)


def coverage(bundle,run,lock):
    """Deduplicate per centre. Both all eligible candidates and released centres are counted."""
    from specbridge_v2.data import Cohort
    from .asset import Assets
    data=Cohort(bundle,2026)
    arm=lock["neural_arm"]
    name="S4" if "_S4_" in arm else "S0p"
    reserve=2 if arm.endswith("reserve2") else 1
    rows=[]
    for fold in range(4):
        fit=np.flatnonzero(data.folds!=fold)
        held=np.flatnonzero(data.folds==fold)
        assets=Assets(data,fit,name,2026,run/"asset_cache")
        fis={i:assets.base_input(i,data.b[i]) for i in held}
        root=run/"releases/seed-2026"/arm/f"fold{fold}"
        for pt in ("fp130","fp100"):
            events=pd.read_csv(root/(pt+"_events.csv"))
            admitted=set(zip(events.loc[events.ir_condition=="correct","sample_id"],events.loc[events.ir_condition=="correct","center_cm"]))
            with np.load(root/(pt+".npz"),allow_pickle=False) as z:
                assert np.array_equal(z["sample_id"],data.ids[held])
                for n,i in enumerate(held):
                    item=fis[i].build(float(z["g"][n]),float(z["c_base"][n]),reserve)
                    centers={}
                    for j,atom in enumerate(item.atoms):
                        if atom.center>=800:centers.setdefault(atom.center,j)
                    for mode in ("candidate","selected_correct"):
                        ids=[j for v,j in centers.items() if mode=="candidate" or (data.ids[i],v) in admitted]
                        vals=item.features[ids,55:62].sum(0)
                        for k,window in enumerate(("2nu","a1+nu","a1-nu","a2+nu","a2-nu","a3+nu","a3-nu")):
                            rows.append(dict(arm=arm,seed=2026,point=pt,fold=fold,sample_id=data.ids[i],species=data.species[i],
                                             center_set=mode,window=window,eligible_centers=len(ids),valid=int(vals[k])))
    frame=pd.DataFrame(rows)
    write_table(run/"harmonic_coverage_by_specimen.csv",frame)
    summary=frame.groupby(["arm","seed","point","center_set","window"],as_index=False)[["valid","eligible_centers"]].sum()
    summary["coverage"]=summary.valid/summary.eligible_centers.where(summary.eligible_centers>0)
    write_table(run/"harmonic_coverage.csv",summary)


def step(run,name,fn,*args):
    out=run/"final_side"/name
    out.mkdir(exist_ok=True,parents=True)
    if (out/"done.json").is_file():return
    started=utc()
    write_json(out/"start.json",dict(step=name,started=started,pid=os.getpid(),source=str(Path(__file__).resolve().parent)))
    try:
        fn(*args)
    except Exception as error:
        write_json(out/"failed.json",dict(step=name,started=started,finished=utc(),error=repr(error)))
        raise
    write_json(out/"done.json",dict(step=name,started=started,finished=utc(),status="complete"))


def exclusive_runtime(run,receipt="timing_isolation.json"):
    """Wait for residual outside work without suspending or killing anyone's process."""
    import psutil
    attempts=[]
    while True:
        devices=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader,nounits"],
                               check=True,capture_output=True,text=True).stdout.strip().splitlines()
        if len(devices)!=1 or "V100" not in devices[0]:
            raise ValueError(f"Unexpected card for deterministic timing: {devices}")
        live=subprocess.run(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],
                            check=True,capture_output=True,text=True).stdout.splitlines()
        gpu_pids=[int(p.strip()) for p in live if p.strip().isdigit()]
        competing=[]
        for p in psutil.process_iter(["pid","cmdline"]):
            try:
                args=p.info["cmdline"] or []
                if any(a in {"physpec_bridge.classic","physpec_bridge.simple_worker","physpec_bridge.train_worker",
                             "physpec_bridge.report","physpec_bridge.stats","physpec_bridge.cand_reach",
                             "physpec_bridge.deployment","physpec_bridge.audit_efficiency"} for a in args):
                    competing.append(p.info["pid"])
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass
        sample=dict(observed=utc(),gpu=devices[0],gpu_compute_pids=gpu_pids,competing_cpu_jobs=competing)
        if not attempts or attempts[-1]["gpu_compute_pids"]!=gpu_pids or attempts[-1]["competing_cpu_jobs"]!=competing:
            attempts.append(sample)
            write_json(run/"final_side"/receipt,dict(samples=attempts))
        if not gpu_pids and not competing:
            return
        time.sleep(10)


def run_side(bundle,run,archive,device,command):
    torch.set_num_threads(1)
    (run/"final_side").mkdir(exist_ok=True,parents=True)
    if command=="preflight":
        step(run,"checkpoint_check",verify_raster,bundle,run)
        step(run,"history_complete_sources",verify_history,archive,run)
        return
    if not (run/"queue/gpu_complete.json").is_file():
        raise RuntimeError("The registered main GPU queue has not completed")
    with (run/"queue/single_v100.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (run/"queue/gpu_complete.json").is_file():
            raise RuntimeError("Main queue completion receipt disappeared")
        # This process has not created a CUDA context yet. Any registered context is a competitor.
        if command=="b250":
            if not (run/"final_side/COMPLETE.json").is_file():raise RuntimeError("Base timing suite is still running")
            exclusive_runtime(run,"b250_timing_isolation.json")
            from .report_figures import make
            step(run,"recovered_b250_timing",lambda:Benchmark(bundle,run,device).timed_b250())
            step(run,"figures_with_b250",make,run)
            return
        exclusive_runtime(run)
        labels=json.loads((run/"lock_physpec.json").read_text())
        from .cand_background import replay
        from .report_mechanisms import harmonic,no_query
        from .report_figures import make
        step(run,"full88_ir_only_replay",replay_all_species_rasters,bundle,run,device)
        for base in ("S0p_B10","S4_B10"):
            arm="PhyPeak-Net_"+base+"_full"
            step(run,"background_"+base,replay,bundle,run,arm,2026,"cpu")
        step(run,"harmonic_coverage",coverage,bundle,run,labels)
        step(run,"harmonic_matched",harmonic,bundle,run)
        for seed in (2026,2027,2028):
            step(run,f"no_query_champion_gate_{seed}",no_query,bundle,run,device,[seed])
        step(run,"efficiency",lambda:Benchmark(bundle,run,device).execute(archive))
        step(run,"figures",make,run)
        write_json(run/"final_side/COMPLETE.json",dict(finished=utc(),main_complete=True,single_v100_lock=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("preflight","finish","b250"))
    for key in ("run","bundle","archive"):p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        run_side(args.bundle,args.run,args.archive,args.device,args.action)
