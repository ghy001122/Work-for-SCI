"""Post-development lock, matched-seed confirmation and evidence assembly."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .scoring import Roster,AXIS,write_json,write_table,summarize
from .release import block,crossfit,select,offsets
from .evaluate import safe,replacement_floor
from .curves import build

ARMS=("S1a","S1b","S2","birth-off","S3a","S3b","S4")
SIMPLE=("S0","S0p")


def inner_statistics(parent):
    files=[parent/f"fold{f}/inner_{j}_fp130_species.csv" for f in range(4) for j in range(3)]
    if not all(p.is_file() for p in files): raise ValueError(f"Incomplete training-side selection evidence: {parent}")
    all_rows=pd.concat([pd.read_csv(p) for p in files])
    # One species may be in the training side of three different outer folds.
    x=all_rows.groupby("species").mean(numeric_only=True)
    for key in ("top1","top1_donor"):
        if key not in x: x[key]=float("nan")
    return {k:float(x[k].mean()) for k in ("rmse","macro_f1","actual_fp","recall","top1",
                                            "rmse_donor","macro_f1_donor","actual_fp_donor","recall_donor","top1_donor")}


def lock(a,roster):
    root=a.run/"reports/seed-2026"
    reps=[]
    variants=[("registered",arm) for arm in ARMS]
    decision=json.loads((a.run/"repair.json").read_text()) if (a.run/"repair.json").exists() else {}
    if decision.get("triggered"): variants.append((decision["variant"],decision["arm"]))
    for variant,arm in variants:
        base=(root if variant=="registered" else root/variant)/arm
        values=inner_statistics(base)
        values.update(arm=arm,variant=variant,kind="neural")
        reps.append(values)
    for name,parent in zip(SIMPLE,("S1a","S1b")):
        x=next(r for r in reps if r["variant"]=="registered" and r["arm"]==parent)
        reps.append(dict(arm=name,kind="simple",variant="registered",**{k:x[k+"_donor"] for k in ("rmse","macro_f1","actual_fp","recall","top1")}))
    for r in reps:
        r["feasible"]=r["actual_fp"]<=1.3+1e-12
        if r["kind"]=="neural":
            r["paired_gain"]=(r["rmse"]<r["rmse_donor"] and r["macro_f1"]>r["macro_f1_donor"] and (np.isnan(r["top1"]) or np.isnan(r["top1_donor"]) or r["top1"]>=r["top1_donor"]))
    neural=[r for r in reps if r["kind"]=="neural" and r["feasible"]]
    diagnostic=not neural
    neural=(max(neural,key=lambda r:(r["paired_gain"],r["recall"],-r["rmse"],-ARMS.index(r["arm"]),r["variant"]=="registered"))
            if neural else next(r for r in reps if r["arm"]=="S1b" and r["variant"]=="registered"))
    simple=max((r for r in reps if r["kind"]=="simple"),key=lambda r:(r["feasible"],r["recall"] if r["feasible"] else -r["actual_fp"],-r["rmse"],r["arm"]=="S0"))
    use_neural=(not diagnostic and neural["paired_gain"] and neural["rmse"]<simple["rmse"] and neural["macro_f1"]>simple["macro_f1"] and (not np.isfinite(simple["top1"]) or neural["top1"]>=simple["top1"]))
    deployed=neural if use_neural else simple
    spec=dict(arm=deployed["arm"],variant=deployed["variant"],seed=2026,point="fp130",fusion=0.05 if deployed["arm"] in ("S2","birth-off","S3a","S3b","S4") else 0.)
    if use_neural:
        root=a.run/"main/seed-2026"
        if deployed["variant"] not in ("registered","swap_repair"): root=root/deployed["variant"]
        parts=[block(root/deployed["arm"]/f"fold{i}/outer/components_correct.npz") for i in range(4)]
        joined={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        cv,_=crossfit(joined,roster); floor=replacement_floor(deployed["variant"],cv)
        ch,_=select(cv,roster,deployed["arm"] in ("S3a","S3b") and np.isfinite(floor),floor)
        decision=ch["fp130"];bias=offsets(joined,roster)
        spec.update(td=decision["td"],tb=decision["tb"],donor_bias=bias[0],birth_bias=bias[1],utility_floor=floor)
    else: spec.update(amplitude_policy="seven-feature positive ridge on 88 species, gain calibrated on distinct OOF predictions before external labels")
    write_table(a.run/"reports/representative_selection.csv",reps)
    rec=dict(protocol="specbridge-v2-next",selection="post-development, training-side only; equal species across repeated inner holdouts",
             scopes_excluded=["outer scoring outcomes","hard341 roster","external labels"],neural_arm=neural["arm"],
             neural_variant=neural["variant"],diagnostic_over_budget=diagnostic,simple_arm=simple["arm"],deployment=spec,primary="fp130",
             family_neural_vs_B_BG=["RMSE/B","F1/B","RMSE/B_G","F1/B_G"],holm_neural_vs_simple=["RMSE","F1"],
             labels_allowed_for_selection="66-species inner groups only; branches needing unavailable legal inner B not selected by scoring halves")
    write_json(a.run/"lock.json",safe(rec));return rec


def boot(pairs,level):
    grouped=[d.delta.to_numpy() for _,d in pairs.groupby("fold")]
    rng=np.random.default_rng(2026)
    res=sum(rng.choice(g,(10000,len(g)),replace=True).sum(1) for g in grouped)/sum(map(len,grouped))
    return np.quantile(res,[(1-level)/2,1-(1-level)/2]).tolist()


def permutation_p(values):
    rng=np.random.default_rng(2026)
    null=(rng.choice([-1,1],size=(10000,len(values)))*values).mean(1)
    return (1+np.sum(abs(null)>=abs(values.mean())-1e-15))/10001.


def fetch_pred(r,path,key="pred"):
    with np.load(path,allow_pickle=False) as z:
        if not np.array_equal(z["raman_axis"],AXIS):raise ValueError(path)
        order=r.indices(z["sample_id"]);v=np.empty((160,625));v[order]=z[key]
        assert len(order)==160
        return v


def final(a,r):
    import os
    lock=json.loads((a.run/"lock.json").read_text())
    neural=lock["neural_arm"];simple=lock["simple_arm"];variant=lock["neural_variant"]
    assets=json.loads((a.run/"baseline_paths.json").read_text())
    rows=[];species=[];results=[];fr=[]
    for seed in (2026,2027,2028):
        repo=a.run/f"reports/seed-{seed}"
        if variant!="registered":repo=repo/variant
        for pt in ("fp130","fp100"):
            simple_path=a.run/f"matched_anchors/seed-{seed}"/simple/"calibrated"/pt/"published.npz"
            fallback=a.run/"anchors_2026"/simple/f"amplitude_{pt}.npz"
            comparison={"neural":fetch_pred(r,repo/neural/pt/"correct/published.npz"),
                        "simple":fetch_pred(r,simple_path if simple_path.is_file() else fallback)}
            for key,name in (("b","B"),("bg","B_G"),("b200plus50","B200+50")):
                path=assets[str(seed)].get(key)
                portable=a.run/f"provenance/frozen_baselines/seed-{seed}/{key}.npz"
                if portable.is_file():path=portable
                if path and Path(path).is_file():comparison[name]=fetch_pred(r,path)
                else:rows.append(dict(seed=seed,point=pt,method=name,status="same_seed_asset_missing"))
            for name,v in comparison.items():
                idx=np.arange(160);s,t,u=r.measure(idx,v);sp,m=summarize(s);_,top=r.ranks(idx,v)
                rows.append(dict(seed=seed,point=pt,method=name,status="measured",**m,top1=top,hard341=int((t.hit & t.hard341).sum())))
                species.append(sp.assign(seed=seed,point=pt,method=name))
        fr+=build(r,a.run,neural,seed,variant)
        from .cases import build as paired_cases
        paired_cases(r,a.run,seed,neural,variant,simple)
    all_sp=pd.concat(species);write_table(a.run/"reports/confirmation_species.csv",all_sp)
    write_table(a.run/"reports/confirmation_scores.csv",rows);write_table(a.run/"reports/froc_source.csv",fr)
    primary=all_sp[all_sp.point=="fp130"]
    for comparator in ("B","B_G","simple"):
        vals=primary[primary.method=="neural"].merge(primary[primary.method==comparator],on=["species","seed","fold"],suffixes=("_n","_c"))
        assert len(vals)==88*3
        for endpoint in ("rmse","macro_f1"):
            vals["delta"]=vals[endpoint+"_n"]-vals[endpoint+"_c"]
            avg=vals.groupby(["fold","species"],as_index=False).delta.mean()
            level=.95 if comparator=="simple" else .9875
            lo,hi=boot(avg,level)
            results.append(dict(point="fp130",method=neural,comparator=comparator,endpoint=endpoint,
                                contrast="neural-minus-reference",delta=avg.delta.mean(),level=level,lower=lo,upper=hi,n_species=len(avg),
                                p_raw=permutation_p(avg.delta.to_numpy()) if comparator=="simple" else None))
    tests=sorted([r for r in results if r["comparator"]=="simple"],key=lambda z:z["p_raw"]);prev=0.
    for j,row in enumerate(tests):
        prev=min(1.,max(prev,(len(tests)-j)*row["p_raw"]));row["p_holm"]=prev
    write_table(a.run/"reports/confirmation_contrasts.csv",results)


def main():
    p=argparse.ArgumentParser()
    for key in ("bundle","run"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--action",choices=["lock","final"],required=True)
    a=p.parse_args();r=Roster(a.bundle)
    if a.action=="lock":
        if not (a.run/"lock.json").exists():lock(a,r)
    else:final(a,r)
if __name__=="__main__":main()
