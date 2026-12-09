"""Offline verification of preregistered releases, their paired tables and confirmation."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .audit_shapes import shape_audit
from .offline_calibration import check, directions, one_row, read
from .offline_confirmation import verify_confirmation
from .report import AXIS, BUDGETS, Roster, write_json, write_table
from .report_arm import FROC_OFFSETS, REFS, froc, read_folds
from .report_replay import archive_order, independent

SIMPLE={"S0","S0p","S0p_B10","S4_B10","S0p_LP10","S4_LP10"}
CLASSIC={"PLS2","1D-CNN-Bridge","1D-VAE","1D-ResUNet"}
BASES=("S0p_B10","S4_B10")
MODELS=[("PhyPeak-Net",b) for b in BASES]+[("PeakAct-Attn",BASES[0])]
SEEDS=(2026,2027,2028)
METRICS=("rmse","macro_f1","actual_fp","recall","top1","hard341_hits")


def archive_manifest(archive):
    paths={}
    for seed in SEEDS:
        for label,key in [("B","b"),("B_G","bg"),("B200plus50","b200plus50")]:
            p=archive/"provenance/frozen_baselines"/f"seed-{seed}"/(key+".npz")
            if p.is_file() or label!="B200plus50" or seed==2026:
                paths[seed,"archive_"+label,"original"]=(p,None)
    root=archive/"reports/seed-2026"
    for donor,method,point in product(["S0","S0p","S4"],["pure_donor","M3","equal","amplitude","B10"],["original",*BUDGETS]):
        paths[2026,f"archive_{donor}_{method}",point]=(root/"controls"/donor/method/point/"published.npz",None)
    for point in ["raw050",*BUDGETS]:
        p=root/"S4"/point
        paths[2026,"archive_S4_legacy",point]=(p/"correct/published.npz",p/"fixed_swap/published.npz")
    return paths


def expected_manifest(lock,archive_paths):
    actions={f"{m}_{b}_{q}" for m,b in MODELS for q in ("full","none")}
    actions.update(f"{m}_{b}_full" for m,b in product(["linear","prior"],BASES))
    neural=lock["neural_arm"]; simple=lock["simple_arm"]; none=lock["no_query_arm"]
    repair=lock["scientific_repair"]
    if repair not in ["original","reserve2","cross050"] or simple not in SIMPLE or none!=neural.replace("_full","_none"):
        raise ValueError("Unexpected registration or locked representative")
    if repair!="original":actions.update(f"PhyPeak-Net_{b}_full_{repair}" for b in BASES)
    if neural not in actions or not neural.startswith(("PhyPeak-Net_","PeakAct-Attn_")) or "_full" not in neural:
        raise ValueError("Locked neural arm is outside the registered family")
    actions.add(neural.replace("_full","_full_no_harmonic"))
    native={(2026,a,p) for a,p in product(actions|SIMPLE|CLASSIC,BUDGETS)}
    native.update((2026,a,"original") for a in CLASSIC)
    native.update(product(SEEDS,[neural,none,simple],BUDGETS))
    return native|set(archive_paths)


def verify_registration(run,archive):
    registered=read(run/"registered_arms.csv").fillna("")
    expected={(m,b,q,"gpu") for m,b in MODELS for q in ("full","none")}
    expected.update((m,"","full","cpu" if m=="PLS2" else "gpu") for m in CLASSIC)
    expected.update((m,b,"fixed","cpu") for b in BASES for m in
                    ("identity","prior","linear_l2","LP10","matched_M3","matched_equal","matched_pure_donor"))
    expected.update((m,"","fixed","cpu") for m in ("B","B_G","B200plus50","S0","S0p","S4_neural_legacy"))
    observed=list(registered[["model","foundation","query","lane"]].itertuples(index=False,name=None))
    if set(observed)!=expected or len(observed)!=len(expected):
        raise ValueError("Registered study arms disagree with the approved experimental design")
    slots=read(run/"registered_slots.csv")
    if (len(slots)!=192 or not (slots.K==3).all()
        or set(zip(slots.point,slots.c_base,slots.w_mse,slots.slot))!=set(product(BUDGETS,[.92,1.],[.25,.75],range(24)))):
        raise ValueError("Registered grid disagrees with two 96-point budgets under K <= 3")
    baseline=read(archive/"provenance/frozen_baselines/index.csv")
    required=set(product(SEEDS,["b","bg","b200plus50"]))
    if len(baseline)!=len(required) or set(zip(baseline.seed,baseline.method))!=required:
        raise ValueError("Missing baseline availability registration")
    for rec in baseline.itertuples():
        path=archive/"provenance/frozen_baselines"/f"seed-{rec.seed}"/(rec.method+".npz")
        if rec.state=="available":
            if not path.is_file():raise FileNotFoundError(path)
        elif rec.method!="b200plus50" or rec.seed==2026 or rec.state!="same_seed_missing" or path.exists():
            raise ValueError(f"Incorrect recorded availability of {path}")


def freeze_schema(run,seed,arm,point,r,kind):
    root=run/"releases"/f"seed-{seed}"/arm
    required={"pred","sample_id","raman_axis","species","swap"}
    if kind in ["action","simple"]:
        required.update([*REFS,"g","c_base","action_count","half","infeasible","row"])
    if kind=="action":
        required.update(["k1","k2","gaussian","rawU0","event_froc_preds","event_froc_tau","event_froc_offsets",
                         "slot","tau_slot","tau","w_mse","swap_id","adaptation_fp","adaptation_feasible"])
    if kind=="simple":required.add("donor_id")
    if kind=="classic":
        required.update(["fold","score_half"])
        required.update(["linear_preclip"] if point=="original" else ["tau","adaptation_feasible","adaptation_fp"])
    for f in range(4):
        path=root/f"fold{f}"/(point+".npz")
        with np.load(path,allow_pickle=False) as z:
            if required-set(z.files):raise ValueError(f"{path} missing arrays {sorted(required-set(z.files))}")
            ids=z["sample_id"];idx=r.indices(ids)
            if len(idx)!=len(set(idx)) or set(idx)!=set(np.flatnonzero(r.folds==f)) or not np.array_equal(z["raman_axis"],AXIS):
                raise ValueError(f"Wrong release identities or axis in {path}")
            if kind=="action" and not np.array_equal(z["event_froc_offsets"],FROC_OFFSETS):
                raise ValueError(f"Wrong frozen FROC path in {path}")
    data=read_folds(run,seed,arm,point,r)
    for key in ["pred","swap",*REFS,"k1","k2","gaussian","rawU0","linear_preclip","event_froc_preds"]:
        if key in data:
            shape=(160,11,625) if key=="event_froc_preds" else (160,625)
            if data[key].shape!=shape or not np.isfinite(data[key]).all():raise ValueError(f"Invalid {key} for {arm}/{point}")
    if "half" in data:np.testing.assert_array_equal(data["half"],r.halves)
    if "swap_id" in data:np.testing.assert_array_equal(data["swap_id"],r.swap_ids)
    if "row" in data:np.testing.assert_array_equal(data["row"],np.arange(160))
    if "action_count" in data:
        k=data["action_count"];cap=3 if kind=="action" else 0
        if not np.isin(k,range(cap+1)).all():raise ValueError("Released action count exceeds K")
    if kind=="simple" or arm.startswith("prior_") or "_none" in arm:
        np.testing.assert_array_equal(data["pred"],data["swap"],err_msg="Query-independent intervention changed spectrum")
    if kind=="simple":
        np.testing.assert_array_equal(data["pred"],data["no_action_same_cg"],err_msg="Simple identity control changed spectrum")
    return data


def classify(arm):
    if arm in CLASSIC:return "classic"
    if arm in SIMPLE:return "simple"
    if arm.startswith(("PhyPeak-Net_","PeakAct-Attn_","prior_","linear_")):return "action"
    raise ValueError(f"Unregistered release kind {arm}")


def score_spectra(r,data):
    spectra={}
    for name in ["pred","swap",*REFS]:
        if name not in data:continue
        if data[name].shape!=(160,625) or not np.isfinite(data[name]).all():
            raise ValueError(f"Incomplete frozen spectrum for {name}")
        same=next((k for k in spectra if np.array_equal(data[k],data[name])),None)
        if same:
            spectra[name]=spectra[same]
        else:
            by,agg=independent(r,data[name])
            by["fold"]=[r.folds[np.flatnonzero(r.species==s)[0]] for s in by.index]
            spectra[name]=(by,agg)
    return spectra


def verify_rows(spectra,rows,point,check_swap=True):
    main,agg=spectra["pred"]
    macro=one_row(rows[rows.scope=="macro"],"macro race")
    sp=rows[rows.scope=="species"].set_index("species",verify_integrity=True)
    if len(sp)!=88 or set(sp.index)!=set(main.index):raise ValueError("Missing or unexpected species")
    sp=sp.loc[main.index]
    for key in ["tp","fp","fn","fold","n",*METRICS]:check(sp[key],main[key],"species "+key)
    for key,v in agg.items():check(macro[key],v,"macro "+key)
    for key,v in {"n_specimens":160,"n_species":88,"n_queries":72,"n_query_species":main.top1.notna().sum()}.items():
        check(macro[key],v,"denominator "+key)
    budget=BUDGETS.get(point)
    status="original" if budget is None else "compliant" if agg["actual_fp"]<=budget else "over_budget"
    if macro.score_budget_status!=status:raise ValueError("Wrong scoring-side macro FP status")
    if check_swap and "swap" in spectra:
        delta=main.macro_f1-spectra["swap"][0].macro_f1
        check(macro.query_swap_delta_f1,delta.mean(),"fixed swap macro")
        if not str(macro.arm).startswith("archive_"):check(sp.query_swap_delta_f1,delta,"fixed swap species")
    for name,tag in REFS.items():
        if name not in spectra:continue
        ref,stat=spectra[name]
        for key in METRICS:
            diff=main[key]-ref[key];total=diff.sum() if key=="hard341_hits" else diff.mean()
            col=tag+"_delta_"+key
            check(macro[col],total,"paired macro "+col);check(sp[col],diff,"paired species "+col)
        col=tag+"_ref_actual_fp";check(macro[col],stat["actual_fp"],col);check(sp[col],ref.actual_fp,col)
        status="compliant" if stat["actual_fp"]<=budget else "over_budget"
        col=tag+"_ref_macro_budget_status"
        if macro[col]!=status or not (sp[col]==status).all():raise ValueError("Wrong reference budget status "+tag)


def verify_direction_rows(roster, point, arr, species, rows, receipts):
    table=rows[rows.scope=="direction"]
    if len(table)!=8 or set(zip(table.fold,table.score_half))!=set(product(range(4),range(2))):
        raise ValueError("Wrong direction roster in race")
    for row in table.itertuples():
        use=(roster.folds==row.fold)&(roster.halves==row.score_half)
        sub=species.loc[sorted(set(roster.species[use]))]
        for key in ["rmse","macro_f1","actual_fp","recall"]:
            check(getattr(row,key),sub[key].mean(),"held half metric "+key)
        status="compliant" if sub.actual_fp.mean()<=BUDGETS[point] else "over_budget"
        if row.score_budget_status!=status:raise ValueError("Incorrect scoring-half feasibility")
        receipt=receipts[point,int(row.fold),int(row.score_half)]
        check(row.adaptation_fp,receipt["adapt_fp"],"recorded adaptation FP")
        check(row.adaptation_feasible,receipt["feasible"],"recorded adaptation feasibility")
        for key in ["g","c_base","tau","w_mse","tau_slot"]:
            if key in arr:check(getattr(row,key),arr[key][use],"reported frozen half parameter "+key)


def side_tables(r,arr,groups,key,point,archived):
    idx=np.arange(160);_,truth,_=r.measure(idx,arr["pred"])
    shape,_=shape_audit(r,idx,arr["pred"],truth)
    for table,si in [("baseline_physics",False),("baseline_physics_si",True)]:
        wanted=shape.set_index(shape.fold.astype(str)).sort_index()
        got=groups[table].get_group(key)
        got=got.set_index(got.fold.astype(str),verify_integrity=True).sort_index()
        if list(wanted.index)!=list(got.index):raise ValueError(f"Missing physics folds in {key}")
        for col in shape:
            if col=="fold" or (col not in ("n_specimens","n_species") and col.startswith("si_")!=si):continue
            check(got[col],wanted[col],f"{key} {col}")
    if not archived and point in BUDGETS:
        route=froc(r,idx,arr)
        cols=["path","prominence","threshold_slot_offset"]
        got=groups["froc"].get_group(key).sort_values(cols).reset_index(drop=True)
        route=route.sort_values(cols).reset_index(drop=True)
        if len(route)!=len(got) or got.path.tolist()!=route.path.tolist():raise ValueError(f"Missing FROC path in {key}")
        for col in route:
            if col!="path":check(got[col],route[col],f"{key} FROC {col}")


def verify(run,bundle,archive,partial=False,arms=None,out=None):
    if arms and not partial:raise ValueError("Restricting the arm roster requires --partial")
    out=Path(out) if out else run/"replay"/("partial" if partial else "")
    final_receipt=out/"VERIFIED.json"
    if not partial and final_receipt.exists():final_receipt.unlink()
    r=Roster(bundle);lock={} if partial else json.loads((run/"lock_physpec.json").read_text(encoding="utf-8-sig"))
    names=["race_live","baseline_physics","baseline_physics_si","froc"]
    groups={n:read(run/(n+".csv")).groupby(["seed","arm","point"],sort=False) for n in names}
    available=set(groups["race_live"].groups)
    paths=archive_manifest(archive)
    if partial:
        sel=set(arms or (a for _,a,_ in available))
        if sel-{a for _,a,_ in available}:raise ValueError("Requested arm absent from race: "+str(sel-{a for _,a,_ in available}))
        registry={k for k in available if k[1] in sel}
        for seed,arm in {(s,a) for s,a,p in registry if not a.startswith("archive_")}:
            required=["fp130","fp100"]+(["original"] if arm in CLASSIC else [])
            if not {(seed,arm,p) for p in required}<=registry:raise ValueError(f"Missing registered workpoint for {arm}")
    else:
        verify_registration(run,archive)
        registry=expected_manifest(lock,paths)
        if registry!=available:raise ValueError(f"Final race roster disagreement: missing={sorted(registry-available)}, unexpected={sorted(available-registry)}")
        for name in ["baseline_physics","baseline_physics_si","froc"]:
            required={k for k in registry if name!="froc" or (not k[1].startswith("archive_") and k[2] in BUDGETS)}
            if required!=set(groups[name].groups):raise ValueError(f"Wrong {name} method/seed/workpoint roster")
    all_scores={};rows=[];grids=[]
    for seed,arm in sorted({(s,a) for s,a,p in registry}):
        points=sorted(p for s,a,p in registry if (s,a)==(seed,arm))
        archived=arm.startswith("archive_")
        if archived:
            arrays={}
            for point in points:
                source,sw=paths[seed,arm,point]
                arrays[point]={"pred":archive_order(r,source)}
                if sw:arrays[point]["swap"]=archive_order(r,sw)
        else:
            kind=classify(arm)
            arrays={p:freeze_schema(run,seed,arm,p,r,kind) for p in points}
            directory=run/"releases"/f"seed-{seed}"/arm
            calibrated=directions(directory,r,kind,arrays);grids.extend(calibrated)
            receipt_map={(v["point"],v["fold"],v["score_half"]):v for v in calibrated}
        for point,arr in arrays.items():
            key=(seed,arm,point);spectra=score_spectra(r,arr);all_scores[key]=spectra
            race=groups["race_live"].get_group(key)
            verify_rows(spectra,race,point)
            if not archived and kind!="classic":
                verify_direction_rows(r,point,arr,spectra["pred"][0],race,receipt_map)
            side_tables(r,arr,groups,key,point,archived)
            rows.append(dict(seed=seed,arm=arm,point=point,species=88,specimens=160,**spectra["pred"][1]))
        print(f"replayed {seed}/{arm} {','.join(points)}",flush=True)
    if not rows:raise ValueError("No complete published spectra selected")
    write_table(out/"from_625_spectra.csv",rows)
    if grids:write_table(out/"workpoint_audit.csv",grids)
    if partial:
        write_json(out/"PARTIAL.json",dict(complete=False,replayed_workpoints=len(rows),arms=sorted({k[1] for k in registry})))
        return
    checks=verify_confirmation(read(run/"confirmation.csv"),all_scores,lock,verify_rows)
    write_table(out/"confirmation_replay.csv",checks)
    write_table(out/"primary_intervals.csv",[v for v in checks if v["family"]=="primary"])
    write_json(final_receipt,dict(verified=True,replayed_workpoints=len(rows),intervals=4,mechanism_holm=4,
                                  calibration_directions=len(grids),absolute_tolerance=1e-10,
                                  sources="four full outer folds and archived 625-bin spectra"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    for arg in ("run","bundle","archive"):parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--partial",action="store_true");parser.add_argument("--arm",action="append")
    args=parser.parse_args();verify(args.run,args.bundle,args.archive,args.partial,args.arm,args.out)
