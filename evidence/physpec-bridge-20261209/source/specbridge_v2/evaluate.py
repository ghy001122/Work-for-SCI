"""Adapt on eleven species, freeze decisions, then score the opposite eleven."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .release import Composer,OFF,POINTS,adjust,block,crossfit,offsets,select,subset,scan_path
from .scoring import AXIS,Roster,paired,summarize,write_json,write_table


def safe(o):
    if isinstance(o,dict): return {k:safe(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [safe(v) for v in o]
    if isinstance(o,(np.integer,np.floating)): o=o.item()
    if isinstance(o,float) and np.isinf(o): return "ALL_OFF"
    return o


def replacement_floor(variant, calibration):
    if variant!="swap_repair": return 0.
    from .repair import exchange_floor
    value=exchange_floor(calibration)
    return OFF if value is None else value


def activity(comp,roster,fold):
    idx=roster.indices(comp["sample_id"])
    valid=comp["donor_valid"].astype(bool)
    # Assign pre-edit donor positions to reference peaks only after component freeze.
    istrue=np.zeros(valid.shape,bool)
    from scipy.optimize import linear_sum_assignment
    origin=comp["origin_cm"]
    for j,i in enumerate(idx):
        for lo,hi,truth in roster.segments[i]:
            pos=np.flatnonzero(valid[j] & (origin[j]>=AXIS[lo]) & (origin[j]<=AXIS[hi-1]))
            if not len(pos) or not len(truth): continue
            d=abs(truth[:,None]-origin[j,pos]); ok=d<=8
            a,b=linear_sum_assignment(np.where(ok,d/8.,min(d.shape)+1))
            istrue[j,pos[b[ok[a,b]]]]=True
    rows=[]
    for label,mask in [("all",valid),("matched_original",valid&istrue),("other_original",valid&~istrue)]:
        gain=comp["gain"][mask]; shift=comp["effective_shift"][mask]
        row=dict(fold=fold,stratum=label,participating_peaks=int(mask.sum()))
        if len(gain):
            row.update(dict(zip(["gain_p10","gain_p50","gain_p90"],np.quantile(gain,[.1,.5,.9]))),
                       fraction_under_03=float((gain<.3).mean()),fraction_over_11=float((gain>1.1).mean()),
                       fraction_near_identity=float((abs(gain-1)<.05).mean()),mean_abs_effective_shift=float(abs(shift).mean()))
        rows.append(row)
    return rows


def conditions(base,arm):
    paths={p.stem[len("components_"):]:p for p in base.glob("components_*.npz")}
    paths["equal_area"]=paths["gain_only"]
    paths["full_budget_donor_only"]=paths["correct"]
    if arm in ("S3a","S3b"):
        paths["low_frequency_open"]=paths["correct"]
        # Apply the intervention directly to one frozen component record. This keeps
        # every donor bit unchanged even on hardware with non-associative scatter sums.
        paths["same_weights_birth_off"]=paths["correct"]
    if arm=="S4":
        for condition in ("retrieval_only","density_only","residual_only","retrieval_both_off"):
            path=base.parent/condition/"components_correct.npz"
            if not path.is_file():raise FileNotFoundError(path)
            paths[condition]=path
    return paths


def fold_evaluate(r,a,f,root,dest):
    src=root/f"fold{f}"
    part=src/"outer"
    data=block(part/"components_correct.npz")
    idx=r.indices(data["sample_id"])
    assert len(idx)==40 and np.all(r.folds[idx]==f) and np.array_equal(r.halves[idx],data["score_half"])
    birth=a.arm in ("S3a","S3b")
    choices={}; fitted={}; ledger=[]; traces=[]
    for h in (0,1):
        adap=subset(data,data["score_half"]!=h)
        assert len(set(adap["species"]))==11 and not set(adap["species"])&set(data["species"][data["score_half"]==h])
        calibration,proof=crossfit(adap,r)
        floor=replacement_floor(a.variant,calibration)
        chosen,curve=select(calibration,r,birth and np.isfinite(floor),floor)
        for v in chosen.values(): v["utility_floor"]=floor
        # The final fit is deterministic, uses only the adaptation half, and produces two intercepts.
        bias=offsets(adap,r); fitted[h]=bias; choices[h]=chosen
        traces.append(dict(score_half=h,groups=proof,light_refit_bias=bias))
        for pt,v in chosen.items(): ledger.append(dict(fold=f,score_half=h,point=pt,**v))
    write_json(dest/"frozen.json",safe(dict(decisions=choices,light_fits=traces)))
    write_table(dest/"thresholds.csv",ledger)
    acts=activity(data,r,f);write_table(dest/"m2_activity.csv",acts)
    outputs={}
    files=conditions(part,a.arm)
    if a.arm=="S4" and a.limit_specimens is None and a.variant=="registered":
        identity=pd.DataFrame(dict(sample_id=data["sample_id"],species=data["species"],fold=f,selected=data["donor_id"]))
        for name in ("retrieval_only","density_only","residual_only","retrieval_both_off"):
            record=block(files[name])
            if not np.array_equal(record["sample_id"],identity.sample_id.to_numpy()):raise ValueError("Different retrieval roster")
            identity[name]=record["donor_id"]
        anchors=pd.read_csv(a.run/"anchors_2026/donor_changes.csv").set_index("sample_id").loc[identity.sample_id]
        identity["legacy"]=anchors.S0.to_numpy();identity["density"]=anchors.S0p.to_numpy()
        if not (identity.retrieval_both_off==identity.legacy).all() or not (identity.density_only==identity.density).all():
            raise ValueError("Retrieval switches fail to restore frozen donor identities")
        identity["changed_from_legacy"]=identity.selected!=identity.legacy
        identity["changed_from_density"]=identity.selected!=identity.density
        write_table(dest/"donor_changes.csv",identity)
    for name,path in files.items():
        c=data if path==part/"components_correct.npz" else block(path)
        assert np.array_equal(c["sample_id"],data["sample_id"])
        for point in POINTS:
            result=np.empty((len(idx),625))
            empty=0
            events=[]
            for h in (0,1):
                loc=c["score_half"]==h
                cp=Composer(adjust(subset(c,loc),fitted[h]))
                ch=choices[h][point]
                td,tb=ch["td"],ch["tb"]
                if name=="full_budget_donor_only":
                    td=ch.get("donor_full_td",td);tb=OFF
                if name in ("gain_only","equal_area","identity","same_weights_birth_off"): tb=OFF
                v=name if name in ("equal_area","gain_only","low_frequency_open") else "correct"
                spec,records=cp.render(td,tb,variant=v,utility_floor=ch["utility_floor"],details=True)
                result[loc]=spec
                empty+=sum(x["empty_retain_mask"] for x in records)
                if name in ("correct","same_weights_birth_off","low_frequency_open") and birth:
                    for j,record in enumerate(records):
                        from scipy.signal import peak_prominences,find_peaks
                        peaks,props=find_peaks(spec[j],prominence=0.)
                        for k in np.flatnonzero(cp.data["birth_valid"][j]):
                            center=cp.data["birth_cm"][j,k]
                            near=np.flatnonzero(abs(AXIS[peaks]-center)<=8.)
                            events.append(dict(sample_id=record["sample_id"],component=k,center=center,
                                fitted_fwhm=cp.data["birth_width"][j,k],probability=cp.data["birth_prob"][j,k],
                                isolated_height=cp.data["birth_parts"][j,k].max(),admitted=k in record["birth_indices"],
                                combined_local_prominence=max(props["prominences"][near],default=0.)))
            outputs[name,point]=result
            loc=dest/point;loc.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(loc/f"{name}.npz",sample_id=c["sample_id"],species=c["species"],fold=c["fold"],pred=result,
                                raman_axis=AXIS,empty_retain_mask=empty)
            if events: write_table(loc/f"{name}_candidates.csv",events)
    area_checks=[]
    for point in POINTS:
        gain_only=outputs["gain_only",point]
        flat=outputs["equal_area",point]
        area_error=np.abs((gain_only.astype(float)-flat.astype(float)).sum(1)*2)
        # Component sums are rendered from float32 network outputs.
        tolerance=2e-5+2e-6*(2*np.abs(gain_only).sum(1))
        if (area_error>tolerance).any():raise ValueError("Nonuniform and uniform gains violate equal retained area")
        area_checks.extend(dict(sample_id=s,point=point,abs_area_difference=e) for s,e in zip(data["sample_id"],area_error))
    write_table(dest/"equal_area_checks.csv",area_checks)
    # Score truth in one direction may be scrambled *after* that direction is frozen.
    # Read the altered labels from the actual roster to exercise the deployment path.
    for h in (0,1):
        pos=data["score_half"]==h; test=idx[pos]
        y=r.table["raman"][test].copy();m=r.table["raman_mask"][test].copy()
        try:
            r.table["raman"][test]=y[::-1];r.table["raman_mask"][test]=~m[::-1]
            cp=Composer(adjust(subset(data,pos),fitted[h]))
            ch=choices[h]["fp130"]
            probe=cp.render(ch["td"],ch["tb"],utility_floor=ch["utility_floor"])
            assert np.array_equal(probe,outputs["correct","fp130"][pos])
        finally:
            r.table["raman"][test]=y;r.table["raman_mask"][test]=m
    write_json(dest/"permutation.json",{"pass":True,"directional_after_freeze":True})
    for j in ([] if a.locked_only or a.limit_specimens is not None or a.seed!=2026 or a.variant.startswith("remove_") else range(3)):
        loc=src/f"inner_{j}"
        cv=block(loc/"calibration/components_correct.npz");held=block(loc/"components_correct.npz")
        if set(cv["species"])&set(held["species"]): raise ValueError("Inner calibration overlaps evaluation")
        fit,proof=crossfit(cv,r); floor=replacement_floor(a.variant,fit)
        choice,_=select(fit,r,birth and np.isfinite(floor),floor)
        cp=Composer(adjust(held,offsets(cv,r)));ii=r.indices(held["sample_id"])
        inner=[]
        for pt,ch in choice.items():
            pred=cp.render(ch["td"],ch["tb"],utility_floor=floor)
            ss,_,_=r.measure(ii,pred,ledger=False)
            by,metrics=summarize(ss);inner_ranks,top=r.ranks(ii,pred,inner=True)
            # Frozen, positive-amplitude same-identity donor comparator for registered inner selection.
            # Give this comparator its own calibration gain under the same actual budget.
            from .controls import score_choice
            gains=np.r_[.025,np.arange(1,21)*.05]
            draft=cv["donor_core"]+cv["draft_fill"]
            if pt=="raw050": gain=1.
            else:
                take,_=score_choice(r,r.indices(cv["sample_id"]),[draft*g for g in gains],gains,POINTS[pt],False)
                gain=take[0]
            base=(held["donor_core"]+held["draft_fill"])*gain
            bx,_,_=r.measure(ii,base,ledger=False);bby,baseline=summarize(bx)
            base_ranks,btop=r.ranks(ii,base,inner=True)
            if len(inner_ranks): by["top1"]=by.species.map(inner_ranks.groupby("species").top1.mean())
            if len(base_ranks): bby["top1"]=bby.species.map(base_ranks.groupby("species").top1.mean())
            write_table(dest/f"inner_{j}_{pt}_species.csv",by.merge(bby,on="species",suffixes=("","_donor"),validate="one_to_one"))
            valid=held["donor_valid"].astype(bool);g=held["gain"][valid]
            inner.append(dict(fold=f,group=j,point=pt,**metrics,top1=top,baseline_rmse=baseline["rmse"],
                          baseline_f1=baseline["macro_f1"],baseline_fp=baseline["actual_fp"],baseline_top1=btop,
                          tp=int(ss.tp.sum()),delta_tp=int(ss.tp.sum()-bx.tp.sum()),near_identity=float((abs(g-1)<.05).mean()) if len(g) else None,
                          delta_f1=metrics["macro_f1"]-baseline["macro_f1"],delta_rmse=metrics["rmse"]-baseline["rmse"]))
        write_table(dest/f"inner_{j}.csv",inner)
    write_json(dest/"complete.json",{"fold":f,"arm":a.arm,"seed":a.seed,"scoring_version":"paired-ledger-2"})


def pooled(r,a,base,root):
    summaries=[];pair_rows=[];cost=[];activity_rows=[];observed=[]
    for f in range(4):
        activity_rows.append(pd.read_csv(base/f"fold{f}/m2_activity.csv"))
    write_table(base/"m2_activity.csv",pd.concat(activity_rows).assign(arm=a.arm,seed=a.seed))
    choices=pd.concat([pd.read_csv(base/f"fold{f}/thresholds.csv") for f in range(4)])
    write_table(base/"thresholds.csv",choices)
    if all((base/f"fold{f}/donor_changes.csv").is_file() for f in range(4)):
        write_table(base/"donor_changes.csv",pd.concat([pd.read_csv(base/f"fold{f}/donor_changes.csv") for f in range(4)]))
    for pt,budget in POINTS.items():
        results={}
        for file in sorted((base/"fold0"/pt).glob("*.npz")):
            k=file.stem
            ids=[];pred=[]
            for f in range(4):
                with np.load(base/f"fold{f}"/pt/file.name,allow_pickle=False) as z:
                    ids.extend(z["sample_id"]);pred.extend(z["pred"])
            idx=r.indices(ids);pred=np.asarray(pred)
            if len(idx)!=160: raise ValueError("Incomplete four-fold matrix")
            ss,t,u=r.measure(idx,pred);sp,m=summarize(ss);rk,top=r.ranks(idx,pred)
            row=dict(seed=a.seed,arm=a.arm,fold="pooled",condition=k,point=pt,point_kind="fixed_probability" if budget is None else "calibrated",status="completed",donor_method="S0" if a.arm=="S1a" else ("S4" if a.arm=="S4" else "S0p"),**m,top1=top,hard341=int((t.hard341&t.hit).sum()),score_over_budget=bool(budget and m["actual_fp"]>budget),
                    feasible_halves=None if budget is None else int(choices[choices.point==pt].feasible.astype(str).str.lower().eq("true").sum()))
            d=base/pt/k;d.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(d/"published.npz",sample_id=r.ids[idx],species=r.species[idx],fold=r.folds[idx],raman_axis=AXIS,pred=pred)
            write_table(d/"samples.csv",ss); write_table(d/"species.csv",sp);write_table(d/"ranks.csv",rk);write_table(d/"truth_peaks.csv",t)
            for f in range(4):
                half=ss[ss.fold==f]
                _,fm=summarize(half)
                ft=t[t.fold==f]
                rank=rk[rk.fold==f].groupby("species").top1.mean()
                detail=dict(row)
                detail.update(fm,fold=f,top1=rank.mean(),hard341=int((ft.hit&ft.hard341).sum()),
                    hard_n=int(ft.hard341.sum()),score_over_budget=bool(budget and fm["actual_fp"]>budget),
                    feasible_halves=None if budget is None else int(choices[(choices.point==pt)&(choices.fold==f)].feasible.astype(str).str.lower().eq("true").sum()))
                summaries.append(detail)
            if a.arm in ("S3a","S3b") and k=="correct":
                for f in range(4):
                    cp=base/f"fold{f}"/pt/"correct_candidates.csv"
                    if not cp.exists(): continue
                    cand=pd.read_csv(cp)
                    matched=t[t.hit].groupby("sample_id")
                    actual_centres={sid:g.pred_cm.to_numpy() for sid,g in matched}
                    available={sid:g.true_cm.to_numpy() for sid,g in t.groupby("sample_id")}
                    cand["candidate_near_truth"]=[bool(np.any(abs(available.get(sid,np.array([]))-cm)<=8)) for sid,cm in zip(cand.sample_id,cand.center)]
                    cand["near_final_matched_prediction"]=[bool(ok and np.any(abs(actual_centres.get(sid,np.array([]))-cm)<=8)) for sid,cm,ok in zip(cand.sample_id,cand.center,cand.admitted)]
                    write_table(d/f"candidate_trace_fold{f}.csv",cand)
            u=u.assign(arm=a.arm,point=pt,condition=k);cost.append(u)
            results[k]=ss,t,u,rk,row
        cs,ct,cu,cr,cm=results["correct"]
        references=[("ordinary_swap","correct"),("fixed_swap","correct"),("fixed_swap_frozen_attention","correct"),("identity","gain_only"),("equal_area","gain_only"),("gain_only","correct"),("same_weights_birth_off","correct"),("full_budget_donor_only","correct"),("correct","low_frequency_open"),("density_only","retrieval_only"),("residual_only","retrieval_only"),("retrieval_both_off","retrieval_only"),("retrieval_only","correct")]
        for ref,key in references:
            if ref not in results or key not in results: continue
            s,t,u,rk,_=results[ref]; b,bt,bu,br,_=results[key]
            differences,ev=paired(t,bt,s,b,u,bu)
            differences=differences.assign(seed=a.seed,arm=a.arm,point=pt,reference=ref,candidate=key)
            pair_rows.append(differences)
            write_table(base/pt/f"{ref}_to_{key}_peaks.csv",ev)
            ranks=rk.merge(br,on=["sample_id","species","fold"],suffixes=("_ref","_cand"))
            ranks["entered_top1"]=(ranks.top1_ref==0)&(ranks.top1_cand==1);ranks["lost_top1"]=(ranks.top1_ref==1)&(ranks.top1_cand==0)
            write_table(base/pt/f"{ref}_to_{key}_ranks.csv",ranks)
        for key,(_,_,_,_,m) in results.items():
            if key=="correct":
                m.update(delta_f1=m["macro_f1"]-results["ordinary_swap"][4]["macro_f1"],fixed_delta_f1=m["macro_f1"]-results["fixed_swap"][4]["macro_f1"])
            summaries.append(m)
    write_table(base/"summary.csv",summaries)
    write_table(base/"paired.csv",pd.concat(pair_rows))
    write_table(base/"unmatched_predictions.csv",pd.concat(cost))
    update_live(a.run)
    if a.variant=="registered" and a.limit_specimens is None:
        from .report_tables import build
        build(r,a.run,a.seed)


def update_live(run):
    reports=run/"reports";pieces=[];act=[];birth=[]
    if (reports/"anchors_race.csv").exists(): pieces.append(pd.read_csv(reports/"anchors_race.csv"))
    for p in reports.glob("seed-*/*/summary.csv"):
        s=pd.read_csv(p)
        if "condition" not in s or "arm" not in s: continue
        pieces.append(s)
        if (p.parent/"m2_activity.csv").exists(): act.append(pd.read_csv(p.parent/"m2_activity.csv"))
        if p.parent.name in ("S3a","S3b","birth-off") and (p.parent/"paired.csv").exists():birth.append(pd.read_csv(p.parent/"paired.csv"))
    if not pieces:return
    race=pd.concat(pieces,ignore_index=True)
    write_table(reports/"race_live.csv",race)
    mat=race[race.arm.isin(["S0","S0p","S1a","S1b"]) & race.condition.fillna("correct").eq("correct") & (race.fold.astype(str)=="pooled")]
    pending=[dict(seed=2026,arm=arm,point=pt,status="pending") for arm in ["S0","S0p","S1a","S1b"] for pt in POINTS if not ((mat.arm==arm)&(mat.point==pt)&(mat.seed==2026)).any()]
    write_table(reports/"matrix_2x2.csv",pd.concat([mat,pd.DataFrame(pending)]))
    if act:write_table(reports/"m2_activity.csv",pd.concat(act))
    if birth:write_table(reports/"birth_paired.csv",pd.concat(birth))


def main():
    p=argparse.ArgumentParser()
    for k in ("bundle","run"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",required=True);p.add_argument("--seed",type=int,default=2026);p.add_argument("--fold",type=int);p.add_argument("--variant",default="registered");p.add_argument("--limit-specimens",type=int)
    p.add_argument("--locked-only",action="store_true")
    a=p.parse_args();r=Roster(a.bundle)
    root=a.run/"main"/f"seed-{a.seed}";base=a.run/"reports"/f"seed-{a.seed}"
    if a.variant!="registered":
        if a.variant!="swap_repair":root=root/a.variant
        base=base/a.variant
    if a.limit_specimens is not None:root=root/f"pairs-{a.limit_specimens}";base=base/f"pairs-{a.limit_specimens}"
    root=root/a.arm; base=base/a.arm
    for f in ([a.fold] if a.fold is not None else range(4)):
        finished=base/f"fold{f}/complete.json"
        if not finished.is_file() or json.loads(finished.read_text()).get("scoring_version")!="paired-ledger-2":
            fold_evaluate(r,a,f,root,base/f"fold{f}")
    if all((base/f"fold{f}/complete.json").exists() for f in range(4)):pooled(r,a,base,root)
if __name__=="__main__":main()
