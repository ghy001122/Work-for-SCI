"""Evidence-backed rolling/final research review. Reads only released development results."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .scoring import AXIS,Roster,summarize,write_table,write_json


ARMS=("S0","S0p","S1a","S1b","S2","birth-off","S3a","S3b","S4")
POINTS=("fp130","fp100")
COMPARATOR={"S1a":"S0","S1b":"S0p","S2":"S1b","birth-off":"S2","S3a":"birth-off","S3b":"birth-off","S4":"S2"}
METRICS=("rmse","macro_f1","actual_fp","recall","hard341","top1")
RESOLVED={"complete","not_estimable","sealed","blocked_dependency"}


def frame(path):
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def pick(table,**values):
    for k,v in values.items():
        if k not in table:
            return table.iloc[:0]
        table=table[table[k].astype(str)==str(v)]
    return table


def num(x,digits=4,signed=False):
    if x is None or pd.isna(x):
        return "NA"
    return format(float(x),("+" if signed else "")+f".{digits}f")


class Review:
    def __init__(self,run,bundle,verify):
        self.root=Path(run)
        self.reports=self.root/"reports"
        self.out=self.reports/"review"
        self.seed=self.reports/"seed-2026"
        self.aux=self.root/"aux/seed-2026"
        self.verify=verify
        self.roster=Roster(bundle) if verify else None
        self.tasks=[]
        self.checks=[]
        self.arms=[]
        self.costs=[]
        self.flow=[]
        self.text=[]

    def rel(self,path):
        return Path(path).relative_to(self.root).as_posix()

    def fit_file(self,relative):
        portable=self.root/"provenance/fits"/relative
        live=self.root/"main"/relative
        return portable if portable.is_file() or not live.is_file() else live

    def task(self,key,state,note,*evidence):
        self.tasks.append(dict(task=key,status=state,note=note,
                               evidence=" | ".join(self.rel(p) for p in evidence if p.is_file())))

    def needed(self,key,paths,note):
        found=[p for p in paths if p.is_file()]
        status="complete" if len(found)==len(paths) else ("partial" if found else "pending")
        self.task(key,status,note if status=="complete" else "待本轮产物 "+"、".join(self.rel(p) for p in paths if p not in found),*found)
        return status

    def verify_spectrum(self,arm,point,path,row,key="pred"):
        if not path.is_file():
            return False
        diff={}
        with np.load(path,allow_pickle=False) as z:
            ids=z["sample_id"]
            y=z[key]
            ok=(y.shape==(160,625) and len(set(ids))==160 and np.array_equal(z["raman_axis"],AXIS) and np.isfinite(y).all())
            if self.verify and ok:
                idx=self.roster.indices(ids)
                if "fold" in z:ok=ok and np.array_equal(z["fold"],self.roster.folds[idx])
                if "species" in z:ok=ok and np.array_equal(z["species"],self.roster.species[idx])
                s,t,_=self.roster.measure(idx,y)
                _,m=summarize(s)
                _,m["top1"]=self.roster.ranks(idx,y)
                m["hard341"]=int((t.hit&t.hard341).sum())
                for k in METRICS:
                    if k in row and pd.notna(row[k]):
                        diff[k]=abs(float(m[k])-float(row[k]))
                ok=ok and all(d <= (0 if k=="hard341" else 1e-6) for k,d in diff.items())
        self.checks.append(dict(arm=arm,point=point,prediction=self.rel(path),passed=bool(ok),
                scope="published_spectrum_rescored" if self.verify else "spectrum_roster_axis_finite",**diff))
        return bool(ok)

    def equal_area(self,arm,fold):
        """Reconstruct the original release-area check even on older fold snapshots."""
        loc=self.seed/arm/f"fold{fold}"
        result=loc/"equal_area_checks.csv"
        if result.is_file():
            return
        records=[]
        for point in (*POINTS,"raw050"):
            a,b=loc/point/"gain_only.npz",loc/point/"equal_area.npz"
            if not a.is_file() or not b.is_file():return
            with np.load(a,allow_pickle=False) as g,np.load(b,allow_pickle=False) as u:
                if not np.array_equal(g["sample_id"],u["sample_id"]) or not np.array_equal(g["raman_axis"],AXIS) or not np.array_equal(u["raman_axis"],AXIS):
                    raise ValueError(f"Equal-area roster mismatch in {loc}")
                gains=g["pred"].astype(float)
                error=np.abs(2*(gains-u["pred"].astype(float)).sum(1))
                tolerance=2e-5+2e-6*2*np.abs(gains).sum(1)
                if not np.isfinite(error).all() or np.any(error>tolerance):
                    raise ValueError(f"Published gain-only and uniform-gain spectra differ in area in {loc}/{point}")
                records.extend(dict(sample_id=s,point=point,abs_area_difference=e) for s,e in zip(g["sample_id"],error))
        write_table(result,records)

    def isolation(self,loc):
        details=[]
        for fold in range(4):
            frozen=read(loc/f"fold{fold}/frozen.json")
            if not frozen:return False,details
            for record in frozen["light_fits"]:
                half=int(record["score_half"])
                held=set(self.roster.species[(self.roster.folds==fold)&(self.roster.halves==half)])
                allowed=set(self.roster.species[(self.roster.folds==fold)&(self.roster.halves!=half)])
                seen=set()
                for g in record["groups"]:
                    train=set(g["fit_species"]);val=set(g["held_species"])
                    if train&val or val&seen or train|val!=allowed or (train|val)&held:
                        return False,details
                    seen.update(val)
                if seen!=allowed or len(record["groups"])!=3 or len(held)!=11 or len(seen)!=11:
                    return False,details
                details.append((fold,half))
        return set(details)=={(f,h) for f in range(4) for h in range(2)},details

    def training_evidence(self):
        records=[]
        roster=self.roster
        for arm in ARMS[2:]:
            fold_checks=[]
            for fold in range(4):
                base=Path("seed-2026")/arm/f"fold{fold}"
                scopes=[Path(".")]+[Path(f"inner_{j}") for j in range(3)]
                for j in range(3):
                    scopes += [Path(f"inner_{j}/calibration/split_{k}") for k in range(3)]
                proofs={str(scope).replace("\\","/"):self.fit_file(base/scope/"fit_provenance.json") for scope in scopes}
                if not all(path.is_file() for path in proofs.values()):
                    continue
                groups={}
                ok=True
                for scope,path in proofs.items():
                    state=read(path)
                    ix=np.asarray(state["fit_rows"],dtype=int)
                    assigned=set(state["fit_species"])
                    expected=0 if arm=="S2" else 400
                    ok=ok and state["fold"]==fold and state["seed"]==2026 and state["arm"]==arm
                    ok=ok and int(state["steps"])==expected and len(set(ix))==len(ix)
                    if roster is not None:
                        expected_rows=np.flatnonzero(np.isin(roster.species,list(assigned))&(roster.folds!=fold))
                        ok=ok and set(roster.species[ix])==assigned and np.array_equal(np.sort(ix),expected_rows)
                    groups[scope]=assigned
                outer=groups["."]
                ok=ok and len(outer)==66
                if roster is not None:
                    ok=ok and outer==set(roster.species[roster.folds!=fold])
                def split_verified(parent,children):
                    if not all(c<=parent for c in children):return False
                    omitted=[parent-c for c in children]
                    return all(omitted) and set.union(*omitted)==parent and sum(map(len,omitted))==len(parent)
                ok=ok and split_verified(outer,[groups[f"inner_{j}"] for j in range(3)])
                for j in range(3):
                    ok=ok and split_verified(groups[f"inner_{j}"],[groups[f"inner_{j}/calibration/split_{k}"] for k in range(3)])
                fold_checks.append(bool(ok))
                records.append(dict(arm=arm,fold=fold,passed=bool(ok),outer_species=len(outer),updates=expected,
                                    outer=self.rel(proofs["."]),inner_example=self.rel(proofs["inner_0"])))
            status="discrepancy" if not all(fold_checks) else ("complete" if len(fold_checks)==4 else "pending")
            self.task("训练输入和预算 "+arm,status,"核66种外层及三级拟合名册、与评分种互斥和注册步数"
                      if len(fold_checks)==4 else "训练输入证据等待远端或包内拟合元数据")
        if records:
            path=self.out/"fit_checks.csv"
            write_table(path,records)
            for row in self.tasks:
                if row["task"].startswith("训练输入和预算 ") and row["status"]!="pending":
                    row["evidence"]=self.rel(path)
        for arm in ("S1a","S1b"):
            paths=[]
            passed=[]
            for fold in range(4):
                base=Path("seed-2026")/arm/f"fold{fold}"
                paths.extend([self.fit_file(base/"fixed_ir_intervention_inputs.json"),
                              self.fit_file(base/"identity_vs_frozen_amplitude.json")])
                fixed,idn=map(read,paths[-2:])
                if not fixed or not idn:continue
                keys={"sample_id","donor_id","amplitude","original_parts","area","donor_coverage","deployment_support","origin_cm"}
                checks=fixed.get("held_inputs",{})
                passed.append(fixed.get("n_examples")==40 and keys<=checks.keys() and all(checks[k] is True for k in keys)
                              and all(idn.get(pt,{}).get("specimens")==40 and idn[pt]["max_abs"]<=1e-6 for pt in POINTS))
            status="discrepancy" if not all(passed) else ("complete" if len(passed)==4 else "pending")
            self.task("固定干预与继承幅度 "+arm,status,"核原始供体、分量、掩码、整体幅度及恒等谱",*paths)

    def main_arms(self):
        anchors=frame(self.reports/"anchors_race.csv")
        contrasts=frame(self.seed/"paired_contrasts.csv")
        for arm in ARMS:
            loc=self.seed/arm
            simple=arm in ("S0","S0p")
            summary=pick(anchors,arm=arm) if simple else frame(loc/"summary.csv")
            evidence=[]
            valid=[]
            for pt in POINTS:
                s=pick(summary,point=pt,fold="pooled",condition="correct")
                path=self.root/"anchors_2026"/arm/f"amplitude_{pt}.npz" if simple else loc/pt/"correct/published.npz"
                if len(s)!=1 or not path.is_file():
                    continue
                row=dict(s.iloc[0])
                measured=self.verify_spectrum(arm,pt,path,row)
                valid.append(measured)
                e={"seed":2026,"arm":arm,"point":pt,"measured":measured,"source":self.rel(path)}
                e.update({k:row.get(k) for k in (*METRICS,"fixed_delta_f1","delta_f1","feasible_halves")})
                c=pick(contrasts,point=pt,reference=COMPARATOR.get(arm),candidate=arm)
                if len(c)==1:
                    e.update(comparator=COMPARATOR[arm],**{k:c.iloc[0].get(k) for k in ("delta_rmse","delta_macro_f1","delta_actual_fp","entered_top1","left_top1")})
                self.arms.append(e)
                evidence.append(path)
                paired=loc/pt/"fixed_swap_paired.csv" if simple else loc/"paired.csv"
                v=frame(paired)
                if not simple:v=pick(v,point=pt,candidate="correct",reference="fixed_swap")
                rank_path=loc/pt/"fixed_swap_to_correct_ranks.csv"
                if not rank_path.is_file() and simple:rank_path=loc/pt/"fixed_swap_rank_changes.csv"
                ranks=frame(rank_path)
                if "top1_swap" in ranks and "top1_correct" in ranks:
                    ranks["entered_top1"]=(ranks.top1_swap==0)&(ranks.top1_correct==1)
                    ranks["lost_top1"]=(ranks.top1_swap==1)&(ranks.top1_correct==0)
                for _,b in v.iterrows():
                    self.costs.append(dict(arm=arm,point=pt,reference="fixed_swap",candidate="correct",**{
                        k:b.get(k) for k in ("band","gained","lost","hard_gained","hard_lost","net_tp","common","common_mae_ref","common_mae_cand","delta_macro_fp","fp_ref","fp_cand")},
                        retrieval_enter=int(ranks["entered_top1"].sum()) if "entered_top1" in ranks else None,
                        retrieval_exit=int(ranks["lost_top1"].sum()) if "lost_top1" in ranks else None,
                        evidence=self.rel(paired)))
            if not all(valid):
                st="discrepancy"
            elif len(valid)==2 and (simple or all((loc/f"fold{f}/complete.json").is_file() for f in range(4))):
                st="complete"
            elif not valid:st="pending"
            else:st="partial"
            self.task("开发臂 "+arm,st,"核实两预算四折汇总发布谱" if st=="complete" else "双预算实谱或四折评分回执待齐",*evidence)
            if st=="complete" and self.verify and not simple:
                ok,directions=self.isolation(loc)
                self.task(f"11/11 隔离 {arm}","complete" if ok else "discrepancy",
                          f"按冻结名册核实 {len(directions)} 个方向的3组适配拟合/留出物种与对侧评分种互斥",
                          *[loc/f"fold{f}/frozen.json" for f in range(4)])
        regime=read(self.root/"ANCHORS_PASS.json")
        fh=self.root/"old_f3_regression/summary.csv"; fs=frame(fh)
        ad=self.root/"anchors_2026/donor_changes.csv"; donors=frame(ad)
        hs=pick(fs,band="all")
        reg_ok=(regime.get("anchor_rows")==8 and regime.get("metrics")==6 and
                regime.get("changed_donors")==47 and len(donors)==160 and
                "changed" in donors and donors.changed.astype(str).str.lower().eq("true").sum()==47 and
                len(hs)==1 and int(hs.iloc[0].net_tp)==32 and int(hs.iloc[0].hard_gained-hs.iloc[0].hard_lost)==3)
        self.task("T1 锚点与历史逐峰回归","complete" if reg_ok else "discrepancy" if regime else "pending",
                  "四个锚点、47/160 换供体及历史 F3 净增32个真峰和3个困难峰",self.root/"ANCHORS_PASS.json",ad,fh)
        self.needed("接线冒烟与预算发布回归",[self.root/"SHARED_GATE_PASS.json",self.reports/"release_checks.json"],"实例共享冒烟、等面积与双阈预算回归")
        mat=self.reports/"matrix_2x2.csv"
        four={a["arm"] for a in self.arms if a["point"]=="fp130" and a["measured"]}
        ready=all(any(t["task"]=="开发臂 "+a and t["status"]=="complete" for t in self.tasks) for a in ARMS[:4]) and (self.seed/"matrix_2x2_paired.csv").exists()
        self.task("T2 供体 × 编辑四格","complete" if ready else "partial" if four else "pending",
                  "四格实际同谱比较与逐峰对照" if ready else "当前有实谱的臂 "+", ".join(sorted(four.intersection(ARMS[:4]))),mat,self.seed/"matrix_2x2_paired.csv")
        if self.verify:
            for arm in ("S1a","S1b"):
                for f in range(4):
                    self.equal_area(arm,f)
        self.needed("T2 配对交互与等面积控制",[self.seed/"matrix_2x2_interaction.csv",
               *[self.seed/a/f"fold{f}/equal_area_checks.csv" for a in ("S1a","S1b") for f in range(4)]],
               "两种供体的编辑增量之差，并核验非均匀增益的同面积参照")
        birth=self.seed/"birth_paired.csv"
        bp=frame(birth)
        req=[("birth-off","S3a"),("birth-off","S3b"),("S3a","S3b")]
        birth_ready=all(len(pick(bp,reference=x,candidate=y,point=pt,band=band)) for x,y in req for pt in POINTS for band in ("all","800-1200","1200-exact","180-374"))
        self.task("T4 新生配对与分带误报","complete" if birth_ready else ("partial" if len(bp) else "pending"),
                  "三组同预算比较、两预算与四个预定波段",birth)
        if not bp.empty:
            for x,y in req:
                selected=pick(bp,reference=x,candidate=y)
                for _,b in selected.iterrows():
                    self.costs.append(dict(arm=y,point=b.point,reference=x,candidate=y,evidence=self.rel(birth),**{
                        k:b.get(k) for k in ("band","gained","lost","hard_gained","hard_lost","net_tp","common","common_mae_ref","common_mae_cand","delta_macro_fp","fp_ref","fp_cand")}))
        dr=self.seed/"draft_controls.csv"
        drafts=frame(dr)
        names={"b05","b10","no_b","lowpass_b10","background10","foreign_b10","no_fill"}
        done=all(names<=set(pick(drafts,point=pt).get("condition",[])) for pt in POINTS)
        self.task("T3 微量 B 和缺口填补", "complete" if done else "partial" if len(drafts) else "pending",
                  "0/5/10%完整B、低通、背景、异种B、去填补在同权发布谱上比较",dr)
        for method in ("S0","S0p","S4"):
            path=self.seed/"controls"/method/"summary.csv"
            basic=frame(path)
            need={"M3","equal","pure_donor","amplitude","B05","B10"}
            ok=all(need<=set(pick(basic,point=p).get("arm",[])) for p in ("original",*POINTS))
            self.task("T1/T5 同检索强对照 "+method,"complete" if ok else "partial" if len(basic) else "pending","原谱、实际重标定两个预算及轻幅度/混合参照",path)

    def auxiliary(self):
        for key,label,artifacts in (("theory","CRD 准入及理论边界",["crd_groups.csv","normalization.csv"]),
                                   ("theory-check","物理归一化冒烟",["normalization_regression.csv"]),
                                   ("observations","缺带补窗五策略",["window_paired.csv","risk_coverage.csv"]),
                                   ("risk-old","历史冻结风险分数",["historical_risk_replay.csv"]),
                                   ("risk-refresh","新风险代理与冻结风险分数",["risk_aurc.csv","risk_coverage.csv"]),
                                   ("cost-final","九档成本与相图",["cost_phase.csv","cost_actions.csv.gz"])):
            p=self.aux/key
            self.needed("T6 "+label,[p/"DONE.json",*(p/n for n in artifacts)],label)
        summary=self.aux/"summary"
        for lane,arms,table in (("surgery",("Pure-1D-Phys","B-PhysEvo-V2"),"surgery_paired.csv"),
                    ("teachers",("none","raw","schur",*(f"{x}-pseudo{j}" for x in ("raw","schur") for j in (1,2,3))),"teacher_measured.csv")):
            for arm in arms:
                root=self.aux/lane/arm
                files=[root/f"fold{f}/DONE.json" for f in range(4)]
                dependency=[root/f"fold{f}/DEPENDENCY.json" for f in range(4)]
                dep=[p for p in dependency if p.exists() and not p.with_name("DONE.json").exists()]
                if dep:
                    self.task("T5/T6 "+lane+" "+arm,"blocked_dependency",read(dep[0]).get("reason","依赖缺失"),*dep)
                else:
                    self.needed("T5/T6 "+lane+" "+arm,files+[summary/table],"四折及汇总表均已返回")
        cohort=self.aux/"cohort/DONE.json"
        c=read(cohort).get("result",{})
        n=c.get("eligible_species")
        detail=self.aux/"cohort-evidence/DONE.json"
        v=read(detail).get("result",{})
        if n is None:
            self.task("T7 独立种元数据与盲态","pending","元数据回执待到")
        elif n<10 and c.get("target_access") is False and v.get("targets_accessed") is False:
            self.task("T7 独立种元数据与盲态","sealed",f"{n} 个合格物种，门槛 10，独立 Raman 继续封存",cohort,detail)
        else:
            self.task("T7 独立种元数据与盲态","pending","须核所有方法的纯 IR 预测先封存及一次启封回执",cohort,detail)

    def birth_flow(self):
        for arm in ("S3a","S3b"):
            frozen=self.aux/("canonical-"+arm)
            self.needed(f"T4 同一组件缓存出生开关 {arm}",
                        [frozen/"DONE.json",frozen/"paired.csv",frozen/"spectrum_checks.csv",
                         *(frozen/(pt+".npz") for pt in (*POINTS,"raw050"))],
                        "同一次供体前向、已冻结阈值，关闭出生后再渲染")
            for pt in POINTS:
                out=self.seed/arm/pt/"correct"
                files=[out/f"candidate_trace_fold{f}.csv" for f in range(4)]
                truth=frame(out/"truth_peaks.csv")
                off_path=out.parent/"same_weights_birth_off/truth_peaks.csv"
                low_path=out.parent/"low_frequency_open/truth_peaks.csv"
                if not all(x.is_file() for x in files) or truth.empty or not off_path.is_file() or not low_path.is_file():
                    self.task(f"T4 候选到发布 {arm} {pt}","pending","待四折有身份的候选与正式真峰匹配结果")
                    continue
                key=["sample_id","true_cm"]
                for extra_path,label in ((off_path,"hit_when_birth_off"),(low_path,"hit_when_low_open")):
                    canonical=frozen/(pt+".npz")
                    if label=="hit_when_birth_off" and self.verify and canonical.is_file():
                        with np.load(canonical,allow_pickle=False) as z,np.load(out/"published.npz",allow_pickle=False) as pub:
                            idx=self.roster.indices(z["sample_id"])
                            lookup={s:i for i,s in enumerate(pub["sample_id"])}
                            if not np.array_equal(z["pred_correct"],pub["pred"][[lookup[s] for s in z["sample_id"]]]):
                                raise ValueError(f"Correct release diverges from the common-cache replay for {arm}/{pt}")
                            _,comparison,_=self.roster.measure(idx,z["pred_off"])
                    else:
                        comparison=frame(extra_path)
                    comparison=comparison[key+["hit"]].rename(columns={"hit":label})
                    truth=truth.merge(comparison,on=key,how="left",validate="one_to_one")
                    if truth[label].isna().any() or len(comparison)!=len(truth):
                        raise ValueError(f"True-peak ID mismatch between {arm}/{pt}/correct and {extra_path}")
                candidates=pd.concat([pd.read_csv(p) for p in files])
                trace=[]
                grouped=dict(tuple(candidates.groupby("sample_id")))
                for sid,data in truth.groupby("sample_id"):
                    cc=grouped.get(sid,pd.DataFrame(columns=candidates.columns))
                    cm=cc.center.to_numpy(float)
                    ok=cc.admitted.astype(str).str.lower().eq("true").to_numpy()
                    legal=(cm>=374)&(cm<=1428)
                    for row in data.itertuples():
                        near=np.abs(cm-row.true_cm)<=8
                        center_hit=bool(row.hit)
                        near_final=np.abs(cm-row.pred_cm)<=8 if center_hit else np.zeros(len(cm),bool)
                        trace.append(dict(sample_id=sid,species=row.species,fold=row.fold,true_cm=row.true_cm,
                             hard341=bool(row.hard341),candidate_reachable=bool(near.any()),
                             in_release_domain_reachable=bool((near&legal).any()),
                             admitted_near_truth=bool((near&ok).any()),released_hit=center_hit,
                             near_admitted_and_final_hit=bool(center_hit and (near&near_final&ok).any()),
                             gain_vs_same_weights_off=center_hit and not row.hit_when_birth_off,
                             loss_vs_same_weights_off=not center_hit and row.hit_when_birth_off,
                             gain_when_low_open=not center_hit and row.hit_when_low_open,
                             loss_when_low_open=center_hit and not row.hit_when_low_open))
                table=pd.DataFrame(trace)
                path=self.out/"birth_flow"/arm/f"{pt}_truth_ids.csv"
                write_table(path,table)
                for name,mask in (("all",np.ones(len(table),bool)),("800-1200",table.true_cm.between(800,1200,inclusive="left")),
                                  ("1200-exact",table.true_cm==1200),("180-374",table.true_cm.between(180,374,inclusive="left"))):
                    for stratum,keep in (("all_truth",mask),("hard341",mask&table.hard341)):
                        s=table[keep]
                        self.flow.append(dict(arm=arm,point=pt,band=name,stratum=stratum,truth_peaks=len(s),
                             **{col:int(s[col].sum()) for col in ("candidate_reachable","in_release_domain_reachable",
                                  "admitted_near_truth","released_hit","near_admitted_and_final_hit","gain_vs_same_weights_off",
                                  "loss_vs_same_weights_off","gain_when_low_open","loss_when_low_open")},
                             source=self.rel(path)))
                self.task(f"T4 候选到发布 {arm} {pt}","complete","按固定真峰ID追踪8 cm⁻¹邻近、合法发布波段、同权开关和低频重开",path,*files,off_path,low_path)

    def confirmation(self):
        root=self.root
        lock=read(root/"lock.json")
        self.needed("唯一修复门控",[root/"repair.json"],"fold0 三组训练内留种门控已记录")
        self.needed("T7 两代表与唯一部署锁定",[root/"lock.json",self.reports/"representative_selection.csv"],"唯一部署配置和神经/强简单代表已落盘")
        if lock:
            rep=lock["neural_arm"];variant=lock.get("neural_variant","registered")
            for seed in (2027,2028):
                repo=self.reports/f"seed-{seed}"
                if variant!="registered":repo/=variant
                strong=root/"matched_anchors"/f"seed-{seed}"/lock["simple_arm"]
                paths=[repo/rep/"summary.csv",*[repo/rep/pt/"correct/published.npz" for pt in POINTS],
                       *[strong/k/pt/"published.npz" for pt in POINTS for k in ("calibrated","B_inherited","B_recalibrated")]]
                self.needed("T7 同种子代表与混合 "+str(seed),paths,"重跑神经及确定性幅度/匹配种子B")
            switches=["remove_shift","remove_gain"]
            if rep in ("S2","birth-off","S3a","S3b","S4"):switches.append("remove_B")
            if rep in ("S3a","S3b"):switches.append("remove_birth")
            if rep=="S4":switches.append("remove_rerank")
            for switch in switches:
                loc=self.seed/switch/rep
                self.needed("T7 单开关 "+switch,[loc/"summary.csv",loc/"fp130/correct/published.npz"],"按锁定神经代表的实际部件配对")
            for limit in (14,40,80,120):
                if limit==120:
                    current=self.seed if variant=="registered" else self.seed/variant
                    self.needed("T7 嵌套少配对 120",[root/"queue/pairs/reuse-120.json",
                                current/rep/"fp130/correct/published.npz",root/"anchors_2026"/lock["simple_arm"]/"amplitude_fp130.npz"],
                                "完整120件，复用既有两代表同折谱")
                    continue
                main=Path("seed-2026")
                score=self.seed
                if variant!="registered":
                    if variant!="swap_repair": main/=variant
                    score/=variant
                main=main/f"pairs-{limit}"/rep
                score=score/f"pairs-{limit}"/rep
                skipped=[main/f"fold{f}/NOT_ESTIMABLE.json" for f in range(4)]
                if rep in ("S2","S3a","S3b","birth-off"):
                    skipped.extend(main.parent/"S1b"/f"fold{f}/NOT_ESTIMABLE.json" for f in range(4))
                skipped=[self.fit_file(p) for p in skipped if self.fit_file(p).is_file()
                         and not self.fit_file(p.with_name("TRAIN_OK")).is_file()]
                simple=root/"matched_anchors/seed-2026"/f"pairs-{limit}"/lock["simple_arm"]/"calibrated/fp130/published.npz"
                if skipped and simple.exists():
                    self.task("T7 嵌套少配对 "+str(limit),"not_estimable",read(skipped[0]).get("reason","受限子集无法估计"),*skipped,simple)
                else:self.needed("T7 嵌套少配对 "+str(limit),[score/"summary.csv",simple],"固定嵌套标本与两代表")
            deploy=lock["deployment"]
            ck=root/"deployment"/f"seed-{deploy['seed']}"/deploy.get("variant","registered")/deploy["arm"]/"model.pt"
            self.needed("T7 完整88种部署权重",[ck],"唯一部署权重已归档")
        else:
            for label in ("三种子代表","锁后必要消融","14/40/80/120 嵌套少配对","完整88种部署"):
                self.task("T7 "+label,"pending","等待训练内选择和唯一配置锁定")
        self.needed("T7 三种子区间与双FROC",[self.reports/n for n in ("confirmation_scores.csv","confirmation_contrasts.csv","froc_source.csv")],"跨种子先在物种内平均，四项98.75%区间及Holm强对照")
        score_file=self.reports/"confirmation_scores.csv"
        confirmation_scores=frame(score_file)
        baseline_index=root/"provenance/frozen_baselines/index.csv"
        assets=frame(baseline_index)
        for seed in (2027,2028):
            missing=pick(assets,seed=seed,method="b200plus50",state="same_seed_missing")
            unavailable=pick(confirmation_scores,seed=seed,method="B200+50",status="same_seed_asset_missing")
            if len(missing)==1 and set(unavailable.get("point",[]))>=set(POINTS):
                self.task(f"T7 同种子 B200+50 {seed}","not_estimable","同种子冻结产物缺失，两个预算均登记为不可估计",
                          score_file,baseline_index)
        curve_file=self.reports/"froc_source.csv"
        if curve_file.is_file():
            curves=frame(curve_file)
            ok=True
            for seed in (2026,2027,2028):
                for pt in POINTS:
                    a=pick(curves,seed=seed,point=pt,curve="fixed_spectrum")
                    b=pick(curves,seed=seed,point=pt,curve="event_rerender")
                    x=pick(a,step=10);y=pick(b,step=42)
                    ok=ok and set(a.step)==set(range(2,31)) and set(b.step)==set(range(64)) and len(x)==len(y)==1
                    if len(x)==len(y)==1:
                        ok=ok and np.allclose(x[["actual_fp","recall"]],y[["actual_fp","recall"]],atol=1e-10,rtol=0)
            self.task("T7 双FROC在冻结工作点重合","complete" if ok else "discrepancy",
                      "三种子两预算的实测点逐一对照两种扫描",curve_file)
        if (self.reports/"confirmation_contrasts.csv").is_file():
            stat=frame(self.reports/"confirmation_contrasts.csv")
            core=stat[stat.comparator.isin(("B","B_G"))]
            strong=pick(stat,comparator="simple")
            expected={(ref,k) for ref in ("B","B_G") for k in ("rmse","macro_f1")}
            ok=(len(core)==4 and set(zip(core.comparator,core.endpoint))==expected and np.allclose(core.level,.9875) and
                (core.n_species==88).all() and len(strong)==2 and set(strong.endpoint)=={"rmse","macro_f1"} and
                strong.p_holm.notna().all() and np.all(strong.p_holm.between(0,1)))
            self.task("T7 统计族与独立计数","complete" if ok else "discrepancy","四项单项98.75%物种区间与两个Holm校正值",self.reports/"confirmation_contrasts.csv")

    def link(self,path,label):
        return "["+label+"]("+Path(os.path.relpath(path,self.out)).as_posix()+")"

    def findings(self):
        rows=[x for x in self.arms if x["measured"]]
        ledger=pd.DataFrame(self.costs)
        texts=self.text
        texts += ["# SpecBridge-V2 实验复核与逐臂结论","",
                  "开发数据为物种隔离的 160 件标本、88 种。两个工作点分别从各自冻结的 625 点发布谱评分。检索使用既定 72 查询、38 种，困难峰固定为开发队列的 341 个真峰。","",
                  "## 主线逐臂实测","",
                  "| 开发臂 | 工作点 | 宏 RMSE | 宏峰 F1 | 实际 FP/谱 | 宏召回 | 困难峰命中 | Top-1 | 固定幅度换 IR 的 ΔF1 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for x in rows:
            values=[x["arm"],x["point"],num(x["rmse"],5),num(x["macro_f1"],5),num(x["actual_fp"],3),
                    num(x["recall"],4),f"{num(x['hard341'],0)}/341",num(100*x["top1"],2)+"%",num(x["fixed_delta_f1"],4,True)]
            texts.append("| "+" | ".join(values)+" |")
        texts+=["","### 配对结果",""]
        contrasts=frame(self.seed/"paired_contrasts.csv")
        for x in rows:
            if x["point"]!="fp130":continue
            arm=x["arm"]
            ref=COMPARATOR.get(arm,"S0" if arm=="S0p" else None)
            parts=[]
            base=pick(contrasts,point="fp130",reference=ref,candidate=arm)
            if len(base)==1:
                r=base.iloc[0]
                parts.append(f"相对 {ref}，ΔRMSE {num(r.delta_rmse,5,True)}，ΔF1 {num(r.delta_macro_f1,5,True)}，ΔFP/谱 {num(r.delta_actual_fp,3,True)}")
            fp=pick(ledger,arm=arm,reference="fixed_swap",candidate="correct",point="fp130",band="all")
            if len(fp)==1:
                v=fp.iloc[0]
                parts.append(f"正确 IR 相对固定幅度错配新增/丢失真峰 {num(v.gained,0)}/{num(v.lost,0)}，实际 ΔFP/谱 {num(v.delta_macro_fp,3,True)}。共同命中 {num(v.common,0)} 个，峰心 MAE 从 {num(v.common_mae_ref,2)} 变为 {num(v.common_mae_cand,2)} cm⁻¹")
                if pd.notna(v.get("retrieval_enter")):
                    parts.append(f"进入/退出 Top-1 的查询为 {num(v.retrieval_enter,0)}/{num(v.retrieval_exit,0)}")
            evid=self.seed/arm/"paired.csv" if arm not in ("S0","S0p") else self.seed/arm/"fp130/fixed_swap_paired.csv"
            if not parts:parts.append("同谱绝对读数见上表，配对明细待汇回")
            texts.append(f"- **{arm}**　"+"。".join(parts)+"。 "+self.link(evid,"逐峰配对"))
        if len(contrasts):
            texts+=["",self.link(self.seed/"paired_contrasts.csv","同检索、两条冻结基线及 B200+50 的各项差值")+"。两条谱的实际 FP 可以不同，表中保留每项差值。"]
        registered=[x for x in rows if x["arm"] not in ("S0","S0p") and x["point"]=="fp130"]
        if registered:
            passed=[x["arm"] for x in registered if x["rmse"]<=.122 and x["macro_f1"]>=.18 and x["actual_fp"]<=1.3 and x["top1"]>=.3684]
            texts+=["",f"目前已核 {len(registered)} 个注册神经臂的主工作点。工程目标为 RMSE ≤ 0.122、F1 ≥ 0.18、实际 FP/谱 ≤ 1.3 且 Top-1 ≥ 36.84%。"+
                   ("满足四项的臂有 "+"、".join(passed)+"。" if passed else "当前已核臂均未同时满足四项。")]
        texts+=["","### 同底图新生与低权 B",""]
        new=ledger[ledger.reference.isin(["birth-off","S3a"])] if "reference" in ledger else pd.DataFrame()
        if len(new):
            texts+=["| 配对 | 工作点 | 波段 | 净增真峰 | 净增困难峰 | 实际 ΔFP/谱 |","|---|---|---|---:|---:|---:|"]
            for _,b in new.iterrows():
                if b.band not in ("all","800-1200","180-374"):continue
                net=b.hard_gained-b.hard_lost
                texts.append(f"| {b.reference} → {b.candidate} | {b.point} | {b.band} | {num(b.net_tp,0,True)} | {num(net,0,True)} | {num(b.delta_macro_fp,3,True)} |")
            texts+=["","困难峰按真峰 ID 计增减，各波段的误报按未匹配预测峰中心归属。1200 cm⁻¹ 边界与同权关闭、满预算供体单支见 "+self.link(self.seed/"birth_paired.csv","新生配对表")+"。"]
            selected=[row for row in self.flow if row["point"]=="fp130" and row["band"]=="all" and row["stratum"]=="hard341"]
            if selected:
                texts+=["","在 341 个开发困难峰中，各臂可提名、已放行邻近成分及最终发布命中可由同一真峰 ID 跟踪。",""]
                for row in selected:
                    texts.append(f"- {row['arm']} 在 341 个困难真峰的 8 cm⁻¹ 邻域内，字典覆盖 {row['candidate_reachable']} 个，"
                                 f"默认发布波段内的候选可达 {row['in_release_domain_reachable']} 个，放行候选覆盖 {row['admitted_near_truth']} 个，"
                                 f"最终谱检出 {row['released_hit']} 个。相对同权关闭新生，新增命中 {row['gain_vs_same_weights_off']} 个、"
                                 f"丢失 {row['loss_vs_same_weights_off']} 个。 "+self.link(self.out/"birth_flow.csv","候选流向表"))
        else:texts.append("同预算无新生、Birth-NMF 和四层 Birth-LISTA 三方结果待齐。")
        draft=frame(self.seed/"draft_controls.csv")
        if len(draft):
            point=pick(draft,point="fp130",fold="pooled")
            no=pick(point,condition="no_b")
            default=pick(point,condition="correct")
            if len(no)==1 and len(default)==1:
                a,b=no.iloc[0],default.iloc[0]
                texts+=["",f"同权加入 5% B 后，宏 RMSE 差 {num(b.rmse-a.rmse,5,True)}，宏 F1 差 {num(b.macro_f1-a.macro_f1,5,True)}，实际 FP/谱差 {num(b.actual_fp-a.actual_fp,3,True)}。"+self.link(self.seed/"draft_controls.csv","正配、低通、异种及去填补读数")]
        anchors=frame(self.root/"anchors_2026/anchors_2026.csv")
        if len(anchors):
            texts+=["","冻结幅度锚点的低比例 B 混合采用对应供体已发布增益。",""]
            for m,n in (("S0","S0_B10"),("S0p","S0p_B05")):
                a=pick(anchors,method=m,budget="fp130");b=pick(anchors,method=n,budget="fp130")
                if len(a)==len(b)==1:
                    aa,bb=a.iloc[0],b.iloc[0]
                    texts.append(f"- {m} → {n} 的 ΔRMSE、ΔF1 和 ΔFP/谱分别为 {num(bb.rmse-aa.rmse,5,True)}、{num(bb.macro_f1-aa.macro_f1,5,True)}、{num(bb.actual_fp-aa.actual_fp,3,True)}。")
        rerank_path=self.seed/"S4/paired.csv"
        rerank=pick(frame(rerank_path),point="fp130",band="all")
        if len(rerank):
            texts+=["","### S4 检索与重新训练",""]
            for ref,cand,label in (("density_only","retrieval_only","固定编辑器，在密度规则上加入残差重排"),
                                   ("residual_only","retrieval_only","固定编辑器，在残差重排上加入密度规则"),
                                   ("retrieval_only","correct","固定完整重排，在新供体上重新训练编辑器")):
                comp=pick(rerank,reference=ref,candidate=cand)
                if len(comp)==1:
                    a=comp.iloc[0]
                    texts.append(f"- {label}后，新增/丢失真峰 {int(a.gained)}/{int(a.lost)}，"
                                 f"困难峰新增/丢失 {int(a.hard_gained)}/{int(a.hard_lost)}，"
                                 f"实际 ΔFP/谱 {num(a.delta_macro_fp,3,True)}。 "+self.link(rerank_path,"S4逐峰配对"))
        texts+=["","## 物理、观测与独立队列",""]
        theory=read(self.aux/"theory/DONE.json").get("result",{})
        if theory:
            texts.append(f"- CRD 历史 {theory['historical_cases']} 条中有 {theory['historical_deficient']} 条在原条件下亏秩。本轮准入 {theory['accepted']} 条，拟合/留出 {theory['fit']}/{theory['hold']}，合成 {theory['families_joined_structure_groups']} 个化学与结构分组。实测元数据有结构 ID 的条数为 {theory['empirical_with_structure_id']}，频移结论限于实际准入与扰动工况。 "+self.link(self.aux/"theory/crd_groups.csv","准入组表"))
        wpath=self.aux/"observations/window_paired.csv"
        win=frame(wpath)
        if len(win):
            comparisons=win[(win.metric=="loss")&(win.candidate=="joint")&win.reference.isin(("fixed","random"))&(win.fraction>0)]
            crosses=sum((comparisons.lower<=0)&(comparisons.upper>=0))
            texts.append(f"- 五种强制选窗策略共用同折模型与遮带。0% 缺带没有可揭窗。联合策略相对固定窗和随机窗的 {len(comparisons)} 项非零缺带损失差中，{crosses} 项物种配对 95% 区间跨零。 "+self.link(wpath,"逐率配对表"))
        tpath=self.aux/"summary/teacher_measured.csv"
        measured=frame(tpath)
        if len(measured):
            for arm in ("raw","schur"):
                rx=pick(measured,arm=arm,point="fp130",readout="full",metric="rmse")
                fx=pick(measured,arm=arm,point="fp130",readout="full",metric="macro_f1")
                if len(rx)==len(fx)==1:
                    texts.append(f"- 实测教师 {arm} 相对 none 的 ΔRMSE 为 {num(rx.iloc[0].delta,5,True)}，ΔF1 为 {num(fx.iloc[0].delta,5,True)}。 "+self.link(tpath,"同预算教师对照"))
        else:texts.append("- 教师实测汇总待到。理论端点与实测 M2 位移核分别结算。")
        risk=self.aux/"risk-refresh/risk_aurc.csv"
        af=frame(risk)
        if len(af):
            vals=af[np.isfinite(af.delta_from_frozen)&(af.proxy!="frozen")].delta_from_frozen
            if len(vals):
                texts.append(f"- 在已登记代理与各缺带工况上，风险–覆盖曲线的部分 AURC 相对既有冻结代理的差值范围为 {num(vals.min(),4,True)} 至 {num(vals.max(),4,True)}，越低表示相同覆盖顺序下的累计风险越低。 "+self.link(risk,"风险–覆盖表"))
        costpath=self.aux/"cost-final/cost_phase.csv"
        cost=frame(costpath)
        if len(cost):
            historical=cost[cost.schedule=="historic"]
            pairs=len(historical[["window_parameter","raman_parameter"]].drop_duplicates())
            texts.append(f"- 历史成本回放含 {pairs} 组补窗/送 Raman 成本参数。零覆盖行的条件风险保持未定义。 "+self.link(costpath,"风险成本相图源"))
        surgery=self.aux/"summary/surgery_paired.csv"
        su=frame(surgery)
        for name in ("Pure-1D-Phys","B-PhysEvo-V2"):
            r=pick(su,arm=name,baseline="b",metric="rmse");f=pick(su,arm=name,baseline="b",metric="macro_f1")
            if len(r)==len(f)==1:texts.append(f"- {name} 相对冻结 B，ΔRMSE {num(r.iloc[0].delta,5,True)}、ΔF1 {num(f.iloc[0].delta,5,True)}。 "+self.link(surgery,"底座配对表"))
        cp=self.aux/"cohort/DONE.json";co=read(cp).get("result",{})
        if co:
            texts.append(f"- 多方向候选 {co.get('prescreen_specimens')} 件/{co.get('prescreen_species')} 种，本轮准入 {co.get('eligible_species')} 种，启封阈值 {co.get('required_species')} 种。元数据回执记录的状态为 {co.get('blind_state')}。 "+self.link(cp,"队列回执"))
        texts+=["","## 锁定与跨种子确认",""]
        lock=read(self.root/"lock.json")
        if lock:
            texts.append(f"神经代表 {lock['neural_arm']}（{lock.get('neural_variant','registered')}），强简单代表 {lock['simple_arm']}，唯一部署 {lock['deployment']['arm']}，主工作点 fp130。 "+self.link(self.root/"lock.json","锁定记录"))
        else:texts.append("唯一配置尚待锁定，当前开发结果只解释种子 2026。")
        stat=self.reports/"confirmation_contrasts.csv"
        confirm=frame(stat)
        if len(confirm):
            texts+=["","| 对照 | 终点 | 神经减对照 | 配对区间 | Holm p |","|---|---|---:|---|---:|"]
            for _,r in confirm.iterrows():
                texts.append(f"| {r.comparator} | {r.endpoint} | {num(r.delta,5,True)} | {num(100*r.level,2)}% [{num(r.lower,5)}, {num(r.upper,5)}] | {num(r.get('p_holm'),4)} |")
            core=confirm[confirm.comparator.isin(("B","B_G"))]
            joint=len(core)==4 and all(v.upper<0 if v.endpoint=="rmse" else v.lower>0 for _,v in core.iterrows())
            texts+=["",("四项同时区间全部通过。" if joint else "四项同时区间未全部通过，联合超越结论受限。")+" "+self.link(stat,"物种配对统计")]
            sc=frame(self.reports/"confirmation_scores.csv")
            if len(sc):
                unavailable=pick(sc,method="B200+50",status="same_seed_asset_missing")
                if len(unavailable):
                    seeds="、".join(map(str,sorted(unavailable.seed.dropna().unique())))
                    texts.append(f"B200+50 在种子 {seeds} 缺少同种子冻结产物，相关对照记为无法估计。")
        for task in self.tasks:
            if task["status"]=="not_estimable":
                texts.append(task["task"]+" 本轮无法估计，"+task["note"]+"。")
        texts+=["","## 未决项与重放",""]
        pending=[r for r in self.tasks if r["status"] not in RESOLVED]
        texts.append("最新证据尚待汇齐。待项包括"+"、".join(x["task"] for x in pending[:5])+("等，完整清单列于任务表。" if len(pending)>5 else "。") if pending else "任务表逐项列出已有结果、无法估计或封存裁定。")
        texts+=["",self.link(self.out/"tasks.csv","任务与证据路径")+"　"+self.link(self.out/"arm_scores.csv","逐臂同谱读数")+"　"+self.link(self.out/"paired_peak_costs.csv","逐峰和误报代价")+"　"+self.link(self.out/"spectrum_checks.csv","发布谱复核记录"),
                "","在项目根目录运行，输入本轮实际运行目录和训练资产目录。","",
                "`python -m specbridge_v2.run_review --run <运行目录> --bundle <训练资产目录> --verify`"]

    def write(self):
        self.out.mkdir(parents=True,exist_ok=True)
        self.main_arms()
        self.training_evidence()
        self.birth_flow()
        self.auxiliary()
        self.confirmation()
        self.findings()
        ready=all(r["status"] in RESOLVED for r in self.tasks) and all(r["passed"] for r in self.checks)
        state=dict(protocol="specbridge-v2-next",run=self.root.name,verified_spectra=self.verify,
                   ready_for_evaluation=ready,complete=ready and not any(r["status"]=="blocked_dependency" for r in self.tasks),
                   pending=[r["task"] for r in self.tasks if r["status"] not in RESOLVED],
                   explicitly_unavailable=[r["task"] for r in self.tasks if r["status"] in ("not_estimable","blocked_dependency")])
        self.out.mkdir(parents=True,exist_ok=True)
        for name,rows in (("tasks",self.tasks),("arm_scores",self.arms),("paired_peak_costs",self.costs),("spectrum_checks",self.checks)):
            write_table(self.out/f"{name}.csv",rows)
        if self.flow:write_table(self.out/"birth_flow.csv",self.flow)
        pending=self.out/"research_review.pending"
        pending.write_text("\n".join(self.text)+"\n",encoding="utf8")
        pending.replace(self.out/"research_review.md")
        write_json(self.out/"review_state.json",state)
        return state


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--verify",action="store_true",help="Recompute all six development endpoints from published predictions")
    parser.add_argument("--final",action="store_true",help="Fail if a required scientific product is unresolved")
    parser.add_argument("--watch",action="store_true",help="Refresh on new scientific snapshots until final verification")
    a=parser.parse_args()
    last=None
    while True:
        sentinel=[a.run/n for n in ("snapshots","lock.json","repair.json","reports/confirmation_contrasts.csv",
                                       "reports/birth_paired.csv","aux/seed-2026/summary/DONE.json",
                                       "queue/final/done.json","queue/deployment/done.json","queue/pairs/done.json")]
        sentinel += [a.run/f"reports/seed-2026/{arm}/summary.csv" for arm in ARMS]
        signature=tuple(p.stat().st_mtime_ns if p.exists() else None for p in sentinel)
        if last!=signature:
            if a.watch:
                subprocess.run([sys.executable,"-X","utf8","-m","specbridge_v2.run_review",
                               "--run",str(a.run),"--bundle",str(a.bundle),"--verify"],check=True,
                               stdout=subprocess.DEVNULL)
                state=read(a.run/"reports/review/review_state.json")
            else:
                state=Review(a.run,a.bundle,a.verify or a.final).write()
            print(json.dumps(state,ensure_ascii=False),flush=True)
            last=signature
        if not a.watch or state["ready_for_evaluation"]:break
        time.sleep(30)
    if a.final and not state["complete"]:
        raise SystemExit(2)
