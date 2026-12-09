"""Train one registered arm. Write only fully scored-direction-independent spectral releases."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from .train_cache import cached_examples

from specbridgex.a_data import random_groups
from specbridge_v2.data import Cohort
from specbridge_v2.scoring import Roster, summarize, write_table
from specbridge_v2.train import put_npz, put_json
from .asset import Assets, fit_g
from .calibration import (BUDGETS, C_VALUES, FROC_OFFSETS, arrays_at_point, build_scored_table,
                          calibrate, choose_checkpoint, composite, contexts,serialized_thresholds)
from .training import Example, Predictor, TrainingData, expected_utility, prior_array, train_head


class Study:
    def __init__(self,args,cohort=None,roster=None):
        self.a=args
        portable_map=Path(args.run)/"baseline_paths.json"
        mapping=os.environ.get("SPB_V2_BASELINES") or (portable_map if portable_map.exists() else None)
        self.d = cohort if cohort is not None else Cohort(args.bundle,args.seed,mapping)
        self.r = roster if roster is not None else Roster(args.bundle)
        if not np.array_equal(self.d.ids,self.r.ids):
            raise ValueError("Dataset and scoring roster identities differ")
        self.arm = f"{args.model}_{args.foundation}_{args.query}"
        if args.no_harmonic: self.arm += "_no_harmonic"
        if args.repair!="original": self.arm += "_"+args.repair
        self.work=Path(args.run)/"training"/f"seed-{args.seed}"/self.arm
        self.releases=Path(args.run)/"releases"/f"seed-{args.seed}"/self.arm
        self.assets_cache={}
        self.inputs_cache={}
        self.reserve=2 if args.repair=="reserve2" else 1
        self.cross_weight=.50 if args.repair=="cross050" else .25
        self.crossfit={}

    def inputs(self,fit,ids,baseline):
        fit=tuple(sorted(map(int,fit)))
        if set(self.d.species[list(fit)]) & set(self.d.species[ids]):
            raise ValueError("Training asset overlaps query species")
        if fit not in self.assets_cache:
            self.assets_cache[fit]=Assets(self.d,np.asarray(fit),self.a.foundation,self.a.seed,
                                          cache_dir=Path(self.a.run)/"asset_cache")
        asset=self.assets_cache[fit]
        result=[]
        for i in ids:
            key=(fit,int(i),baseline)
            if key not in self.inputs_cache:
                self.inputs_cache[key]=asset.base_input(int(i), self.d.b[i] if baseline else None)
            result.append(self.inputs_cache[key])
        return result

    def examples(self,rows,fold):
        return cached_examples(self.a.run,self.a.seed,fold,self.a.foundation,self.reserve,self.d,
                               rows,self.build_examples)

    def build_examples(self,rows,fold):
        """For a supervised species, even gain-calibration assets exclude its entire group."""
        groups=random_groups(self.d,rows,self.a.seed+123+fold)
        out=[]
        for k,target in enumerate(groups):
            pool=np.setdiff1d(rows,target)
            fi=self.inputs(pool,target,False)
            calibration=[]
            cal_ids=[]
            for j,cal in enumerate(groups):
                if j!=k:
                    calibration.extend(self.inputs(np.setdiff1d(pool,cal),cal,False))
                    cal_ids.extend(cal)
            gains=[fit_g(calibration,np.asarray(cal_ids),self.r,budget) for budget in BUDGETS.values()]
            for i,f in zip(target,fi):
                variants=defaultdict(float)
                # Equal nominal shares; two budgets frequently fit exactly the same scale.
                for g in gains:
                    for c in C_VALUES:
                        variants[float(g),c]+=.25
                species=str(self.d.species[i])
                specimen_weight=1./(np.count_nonzero(self.d.species[rows]==species))
                merged=[]
                for (g,c),w in variants.items():
                    item=f.build(g,c,reserve=self.reserve)
                    key=(np.asarray(item.base).tobytes(),tuple(a.uid for a in item.atoms))
                    # Preserve equal nominal weight even for zero donors or coincident c*g.
                    for existing,ex in merged:
                        if key==existing and np.array_equal(item.features,ex.item.features):
                            ex.weight+=w*specimen_weight
                            break
                    else:
                        labels=item.label(self.d.raman[i],self.d.mask[i])
                        merged.append((key,Example(i,species,item,labels,w*specimen_weight)))
                out.extend(e for _,e in merged)
        return out

    def held_context(self,fit,ids,fold,original_b):
        sources=self.inputs(fit,ids,original_b)
        return {int(i):f for i,f in zip(ids,sources)}

    def fit_directions(self,fis,ids,half_labels,budgets):
        """Cache adaptation-only fits and candidate batches. No model or held-out truth here."""
        prepared=[]
        for half in (0,1):
            adapt=ids[half_labels!=half]
            score=ids[half_labels==half]
            asp=self.d.species[adapt]
            if set(asp)&set(self.d.species[score]):
                raise ValueError("Adaptation species leaked into scoring half")
            mapping={s:j%3 for j,s in enumerate(sorted(set(asp)))}
            groups=np.array([mapping[s] for s in asp])
            for budget in budgets:
                g_oof=np.zeros(len(adapt))
                for k in range(3):
                    fit=adapt[groups!=k]
                    g_oof[groups==k]=fit_g([fis[i] for i in fit],fit,self.r,BUDGETS[budget])
                items={c:[fis[i].build(g,c,reserve=self.reserve) for g,i in zip(g_oof,adapt)] for c in C_VALUES}
                # Final g is computed only AFTER the action selection has been frozen.
                prepared.append((half,budget,adapt,score,items,g_oof))
        return prepared

    def evaluate(self,prepared,fis,predictor,fold,scope,outer=False):
        blocks=defaultdict(list)
        calibration, events,fit_records, repair_inputs=[],defaultdict(list),[],[]
        for half,budget,adapt,score,items,g_oof in prepared:
            meta=dict(seed=self.a.seed,arm=self.arm,fold=fold,scope=scope,score_half=half)
            selection,grid=calibrate(build_scored_table(items,predictor),self.r,adapt,budget,meta)
            calibration.extend(grid)
            g=fit_g([fis[i] for i in adapt],adapt,self.r,BUDGETS[budget])
            selection["g"]=g
            score_fi=[fis[i] for i in score]
            released=[f.build(g,selection["c_base"],reserve=self.reserve) for f in score_fi]
            z=predictor(released)
            correct=contexts(released,z,selection["w_mse"])
            original=[q.item.render(q.choose(selection["tau"])) for q in correct]
            if outer:
                other_ids=self.r.indices(self.r.swap_ids[score]) if len(set(self.r.swap_ids[score]))==len(score) else np.asarray([self.r.lookup[s] for s in self.r.swap_ids[score]])
                if np.any(self.d.folds[other_ids]!=fold) or np.any(self.d.species[score]==self.d.species[other_ids]):
                    raise ValueError("Illegal frozen swap donor")
                swap=np.where(self.d.ir_mask[score]&self.d.ir_mask[other_ids],self.d.ir[other_ids],self.d.ir[score])
                alt=[f.build(g,selection["c_base"],reserve=self.reserve,query_ir=x) for f,x in zip(score_fi,swap)]
                for fixed,new in zip(released,alt):
                    if not np.array_equal(fixed.base,new.base) or [a.uid for a in fixed.atoms]!=[a.uid for a in new.atoms]:
                        raise ValueError("Intervention changed the frozen base or candidates")
                arr,ev=arrays_at_point(correct,selection,score_fi,score,contexts(alt,predictor(alt),selection["w_mse"]))
                if (self.a.query=="none" or self.a.model=="prior") and not np.array_equal(arr["pred"],arr["swap"]):
                    raise ValueError("Frozen-geometry IR intervention changed a query-independent release")
                for row in ev:
                    row.update(sample_id=self.d.ids[row["row_index"]],**meta,point=budget,
                               mse_scale=predictor.state["scale"])
                events[budget].extend(ev)
                arr["swap_id"]=self.d.ids[other_ids]
            else:
                arr={"pred":np.asarray(original),"g":np.full(len(score),g),"c_base":np.full(len(score),selection["c_base"])}
            arr.update(row=score,sample_id=self.d.ids[score],species=self.d.species[score],half=np.full(len(score),half))
            blocks[budget].append(arr)
            fit_records.append(dict(**meta,point=budget,c_base=selection["c_base"],w_mse=selection["w_mse"],
                                slot=selection["slot"],tau=selection["tau"],g=g,
                                fit_species="|".join(sorted(set(self.d.species[adapt]))),
                                adapt_ids="|".join(self.d.ids[adapt]),oof_g="|".join(map(str,g_oof)),
                                infeasible=selection["infeasible"],adapt_fp=selection["actual_fp"],Q=selection["Q"]))
            if (not outer and self.a.seed==2026 and fold==0 and self.arm=="PhyPeak-Net_S0p_B10_full"
                and budget=="fp130"):
                repair_inputs.extend(zip(score,score_fi,released,z,[selection]*len(score)))
        results={}
        for budget,parts in blocks.items():
            ids=np.concatenate([p["row"] for p in parts])
            order=np.argsort(ids)
            results[budget]={k:np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
        return results,calibration,events,fit_records,repair_inputs

    def repair_evidence(self,records,model,scope):
        rows=[]
        for i,fi,item,pred,sel in records:
            y=item.label(self.d.raman[i],self.d.mask[i])
            extra=fi.build(sel["g"],sel["c_base"],reserve=2)
            real=extra.label(self.d.raman[i],self.d.mask[i])
            is_useful=lambda ys: bool(np.any((ys[:,0]>0)&(ys[:,1]<=0)))
            row=dict(scope=scope,sample_id=self.d.ids[i],species=self.d.species[i],
                     useful_one=is_useful(y),useful_two=is_useful(real),qualified=bool(len(y)))
            if len(y):
                u=expected_utility(pred,sel["w_mse"])
                p=expected_utility(prior_array(item,model.state["eval_prior"]),sel["w_mse"])
                targets=y.copy()
                targets[:,2]/=model.state["scale"]
                real_u=expected_utility(targets,sel["w_mse"])
                best=lambda vector:min(range(len(vector)),key=lambda j:(-float(vector[j]),item.atoms[j].uid))
                a,b=best(u),best(p)
                row.update(component=item.atoms[a].component,first_utility=real_u[a],prior_first_utility=real_u[b])
            rows.append(row)
        return rows

    def fold(self,fold,force=False):
        dest=self.work/f"fold{fold}"
        release=self.releases/f"fold{fold}"
        if (release/"complete.json").exists() and not force:
            return
        self.assets_cache.clear()
        self.inputs_cache.clear()
        all_train=np.flatnonzero(self.d.folds!=fold)
        outer=np.flatnonzero(self.d.folds==fold)
        assert len(set(self.d.species[all_train]))==66 and len(set(self.d.species[outer]))==22
        inner=random_groups(self.d,all_train,self.a.seed+fold)
        checkpoints=(250,500,750) if self.a.model!="prior" else (250,)
        fold_records=[]
        logs=[]
        reference=self.arm.replace("_no_harmonic","")
        frozen_step=self.a.seed!=2026 or self.a.no_harmonic
        source=Path(self.a.run)/"training"/"seed-2026"/reference/f"fold{fold}"/"selected.json"
        for k,held in enumerate(() if frozen_step else inner):
            scope=f"inner_{k}"
            sub=dest/scope
            summaries=sub/"checkpoints.csv"
            if summaries.exists():
                fold_records.extend(pd.read_csv(summaries).to_dict("records"))
                continue
            fit=np.setdiff1d(all_train,held)
            print(f"{self.arm} fold={fold} {scope} building species-crossfit training contexts",flush=True)
            examples=self.examples(fit,fold)
            dataset=TrainingData(examples,self.a.device)
            trace=train_head(dataset,self.a.model,self.a.query,not self.a.no_harmonic,self.cross_weight,
                             self.a.seed+fold*100+k,checkpoints,sub,self.a.device)
            del dataset,examples
            write_table(sub/"training.csv",trace)
            logs.extend(dict(fold=fold,scope=scope,**v) for v in trace)
            fis=self.held_context(fit,held,fold,False)
            halves={s:j%2 for j,s in enumerate(sorted(set(self.d.species[held])))}
            prepared=self.fit_directions(fis,held,np.asarray([halves[s] for s in self.d.species[held]]),["fp130"])
            summary=[]
            for step in checkpoints:
                pred=Predictor(sub/f"step{step}.pt",self.a.device)
                results,grid,_,params,repair=self.evaluate(prepared,fis,pred,fold,scope)
                arr=results["fp130"]
                species,metrics=summarize(self.r.measure(arr["row"],arr["pred"],ledger=False)[0])
                ranks,top=self.r.ranks(arr["row"],arr["pred"],inner=True)
                species["step"]=step
                species["scope"]=scope
                species["top1"]=species.species.map(ranks.groupby("species").top1.mean()) if len(ranks) else np.nan
                summary.extend(species.to_dict("records"))
                sd=sub/f"eval{step}"
                put_npz(sd/"heldout.npz",arr)
                write_table(sd/"grid.csv",serialized_thresholds(grid))
                write_table(sd/"selection.csv",serialized_thresholds(params))
                if repair:
                    write_table(sd/"repair_evidence.csv",self.repair_evidence(repair,pred,scope))
                print(f"{self.arm} fold={fold} {scope} step={step} inner_Q={composite(metrics):.5f}",flush=True)
            write_table(summaries,summary)
            fold_records.extend(summary)
        if frozen_step:
            original=json.loads(source.read_text(encoding="utf8"))
            selected=int(original["step"])
            provenance=dict(frozen_step_source=str(source),budget_compliant=original["budget_compliant"])
        else:
            records=pd.DataFrame(fold_records)
            selected,ok=choose_checkpoint(records)
            provenance=dict(budget_compliant=bool(ok))
            write_table(dest/"selected_inner_species.csv",records.loc[records.step==selected])
        put_json(dest/"selected.json",dict(step=selected,fit_species=sorted(set(self.d.species[all_train])),
                                          optimizer_updates=0 if self.a.model=="prior" else selected,
                                          model=self.a.model,arm=self.arm,**provenance))
        print(f"{self.arm} fold={fold} refit 66 species, selected updates={selected}",flush=True)
        if not (dest/"outer"/f"step{selected}.pt").exists():
            examples=self.examples(all_train,fold)
            dataset=TrainingData(examples,self.a.device)
            trace=train_head(dataset,self.a.model,self.a.query,not self.a.no_harmonic,self.cross_weight,
                             self.a.seed+fold*100+7,[selected],dest/"outer",self.a.device)
            del dataset,examples
            write_table(dest/"outer"/"training.csv",trace)
        model=Predictor(dest/"outer"/f"step{selected}.pt",self.a.device)
        fis=self.held_context(all_train,outer,fold,True)
        prepared=self.fit_directions(fis,outer,self.d.halves[outer],BUDGETS)
        results,grid,events,params,_=self.evaluate(prepared,fis,model,fold,"outer",True)
        write_table(release/"calibration_grid.csv",serialized_thresholds(grid))
        write_table(release/"thresholds.csv",serialized_thresholds(params))
        for point,arr in results.items():
            if (len(arr["row"])!=40 or len(set(arr["sample_id"]))!=40 or
                not np.array_equal(arr["row"],outer)):
                raise ValueError("Output identity mismatch")
            arr["event_froc_offsets"]=np.array(FROC_OFFSETS)
            arr["raman_axis"]=self.d.axis
            put_npz(release/f"{point}.npz",arr)
            atomic=events[point]
            spectra=[e.pop("frozen_single") for e in atomic]
            put_npz(release/f"{point}_single_atoms.npz",dict(
                sample_id=np.array([e["sample_id"] for e in atomic],dtype=str),
                atom_id=np.array([e["atom_id"] for e in atomic],dtype=str),
                ir_condition=np.array([e["ir_condition"] for e in atomic],dtype=str),
                pred=np.stack(spectra) if spectra else np.empty((0,625)),
                raman_axis=self.d.axis))
            columns=["row_index","sample_id","seed","arm","fold","scope","score_half","point","ir_condition",
                     "atom_id","action","level","center_cm","sources","enhance","width_cm","delta_height",
                     "pred_delta_tp","pred_delta_fp","pred_delta_mse_scaled","mse_scale","utility"]
            write_table(release/f"{point}_events.csv",events[point],columns=columns)
        put_json(release/"complete.json",dict(arm=self.arm,seed=self.a.seed,fold=fold,n=40,
                   steps=0 if self.a.model=="prior" else selected,checkpoint_slot=selected,
                   background_inner="inner_proxy",n_trainable=sum(p.numel() for p in model.net.parameters())))
        from .train_interaction import measure_interactions
        for point in BUDGETS:
            measure_interactions(self.r,release,point)
        print(f"{self.arm} fold={fold} released 40 specimens",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",required=True,type=Path)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--fold",type=int,choices=range(4))
    p.add_argument("--foundation",choices=["S0p_B10","S4_B10"],required=True)
    p.add_argument("--model",choices=["PhyPeak-Net","PeakAct-Attn","linear","prior"],required=True)
    p.add_argument("--query",choices=["full","none"],default="full")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--no-harmonic",action="store_true")
    p.add_argument("--repair",default="original",choices=["original","reserve2","cross050"])
    a=p.parse_args()
    if a.model=="PeakAct-Attn" and a.foundation!="S0p_B10": p.error("Unregistered attention foundation")
    if a.repair!="original" and a.model!="PhyPeak-Net": p.error("Repair applies only to PhyPeak-Net")
    torch.set_num_threads(1)
    from .prelock import reconcile_first_release
    reconcile_first_release(a)
    worker=Study(a)
    for fold in (range(4) if a.fold is None else [a.fold]):
        worker.fold(fold)


if __name__=="__main__":
    main()
