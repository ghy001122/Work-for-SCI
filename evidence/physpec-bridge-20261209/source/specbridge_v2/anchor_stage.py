"""Audit the historical F3 pair and publish the two closed-editor cells."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from .scoring import AXIS, Roster, paired, summarize, write_json, write_table


def audit_history(roster, history, out):
    results=[]
    for key in ["same_weights_birth_off","correct"]:
        ids, pred = [], []
        for fold in range(4):
            with np.load(history / f"fold{fold}/fp130/{key}.npz",allow_pickle=False) as f:
                assert np.all(f["fold"]==fold) and np.array_equal(f["raman_axis"],AXIS)
                ids.extend(f["sample_id"])
                pred.extend(f["pred"])
        idx=roster.indices(ids)
        results.append(roster.measure(idx,np.asarray(pred)))
    (a,at,af),(b,bt,bf)=results
    summary,events=paired(at,bt,a,b,af,bf)
    for band,expected in {"all":(1,33,19,145,.693939),"800-1200":(0,27,13,85,.412879),"1200-exact":(0,0,0,0,0)}.items():
        r=summary.set_index("band").loc[band]
        assert tuple(r[k] for k in ["tp_ref","tp_cand","fp_ref","fp_cand"])==expected[:4]
        assert abs(r.delta_macro_fp-expected[4])<1e-6
    assert len(a)==160 and summary.iloc[0].hard_gained-summary.iloc[0].hard_lost==3
    from score_s0 import score
    for key, (s, t, f) in zip(["same_weights_birth_off","correct"],results):
        spec=[]
        for fold in range(4):
            with np.load(history / f"fold{fold}/fp130/{key}.npz",allow_pickle=False) as data: spec.extend(data["pred"])
        r,*_=score(roster.table["raman"][idx],AXIS,roster.table["raman_mask"][idx],roster.ids[idx],roster.species[idx],roster.folds[idx],np.asarray(spec),{})
        assert np.array_equal(pd.DataFrame(r)[["tp","fp","fn"]],s[["tp","fp","fn"]])
    write_table(out/"summary.csv",summary)
    write_table(out/"events.csv",events)
    write_table(out/"unmatched_predictions.csv",pd.concat([af.assign(condition="birth_off"),bf.assign(condition="correct")]))
    return summary


def main():
    p=argparse.ArgumentParser()
    for key in ["bundle","run","history"]: p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    roster=Roster(a.bundle)
    summary=audit_history(roster,a.history,a.run/"old_f3_regression")
    anchor=a.run/"anchors_2026"
    ref=pd.read_csv(anchor/"anchors_2026.csv")
    changes=pd.read_csv(anchor/"donor_changes.csv")
    assert len(changes)==160 and changes.changed.sum()==47
    race=[]
    for arm in ["S0","S0p"]:
        loc=anchor/arm
        scale=pd.read_csv(loc/"amplitude_fitted_scales.csv")
        donors=pd.read_csv(loc/"amplitude_donor_replay.csv").set_index("sample_id")
        for point,budget in [("fp100",1.),("fp130",1.3)]:
            d=a.run/"reports/seed-2026"/arm/point
            d.mkdir(parents=True,exist_ok=True)
            with np.load(loc/f"amplitude_{point}.npz",allow_pickle=False) as z:
                idx=roster.indices(z["sample_id"])
                correct=z["pred"]
                ordinary=z["query_swap"]
            settings=scale.loc[scale.budget==budget].set_index("sample_id")
            fixed=np.empty_like(correct)
            clean=np.empty_like(correct)
            donor_truth=roster.table["raman"].astype(float)
            with np.load(Path(a.bundle)/"dec07audit/work/s0-v32-20261202/SpectroGen_S0/train_with_source_params.npz") as src:
                ir,ir_mask=src["ir"],src["ir_mask"]
            def closed_editor(query,draft,amplitude,release_gain):
                if not np.isfinite(query).all(): raise ValueError("Nonfinite query")
                return draft*amplitude*release_gain
            for k,i in enumerate(idx):
                sid=roster.ids[i]
                donor=roster.lookup[donors.loc[sid,"donor_id"]]
                pool=np.flatnonzero(roster.folds!=roster.folds[i])
                mask=roster.table["raman_mask"][pool]
                mean=np.divide(np.where(mask,donor_truth[pool],0.).sum(0), mask.sum(0),
                               out=np.zeros(625),where=mask.sum(0)>0)
                base=np.where(roster.table["raman_mask"][donor],donor_truth[donor],mean)
                j=roster.lookup[roster.swap_ids[i]]
                actual_ir=np.where(ir_mask[i],ir[i],0)
                swapped_ir=np.where(ir_mask[i]&ir_mask[j],ir[j],actual_ir)
                params=(base,settings.loc[sid,"amplitude"],settings.loc[sid,"release_gain"])
                clean[k]=closed_editor(actual_ir,*params)
                fixed[k]=closed_editor(swapped_ir,*params)
            assert np.array_equal(clean,fixed)
            # CSV round-trip of float64 parameters may alter the last binary digit.
            if not np.allclose(fixed, correct, atol=2e-15,rtol=2e-15): raise ValueError("Fixed amplitude replay mismatch")
            # The fixed counterfactual and the original use the same serialized parameters and forward.
            np.savez_compressed(d/"published.npz",sample_id=roster.ids[idx],correct=clean,ordinary_swap=ordinary,fixed_swap=fixed,raman_axis=AXIS)
            measures={}
            for name,v in [("correct",clean),("ordinary_swap",ordinary),("fixed_swap",fixed)]:
                ss,tt,ff=roster.measure(idx,v)
                species,metrics=summarize(ss)
                rank,top1=roster.ranks(idx,v)
                measures[name]=(ss,tt,ff,rank,metrics)
                metrics.update(hard341=int((tt.hard341 & tt.hit).sum()),top1=top1)
                write_table(d/f"{name}_species.csv",species)
                write_table(d/f"{name}_ranks.csv",rank)
                write_table(d/f"{name}_unmatched.csv",ff)
            cs,ct,cf,cr,cm=measures["correct"]
            for name in ["ordinary_swap","fixed_swap"]:
                ss,tt,ff,rr,sm=measures[name]
                pair,events=paired(tt,ct,ss,cs,ff,cf)
                write_table(d/f"{name}_paired.csv",pair)
                write_table(d/f"{name}_events.csv",events)
                ranks=rr.merge(cr,on=["sample_id","species","fold"],suffixes=("_swap","_correct"))
                write_table(d/f"{name}_rank_changes.csv",ranks)
            expected=ref[(ref.method==arm)&(ref.budget==point)].iloc[0]
            assert max(abs(cm[k]-expected[k]) for k in cm)<1e-6
            race.append(dict(seed=2026,fold="pooled",arm=arm,donor_method=arm,condition="correct",point=point,point_kind="calibrated",status="completed",feasible_halves=8,**cm,delta_f1=cm["macro_f1"]-measures["ordinary_swap"][4]["macro_f1"],fixed_delta_f1=0.,score_over_budget=cm["actual_fp"]>budget))
        race.append(dict(seed=2026,fold="pooled",arm=arm,donor_method=arm,point="raw050",point_kind="no_native_probability",status="NA"))
    reports=a.run/"reports"
    write_table(reports/"anchors_race.csv",race)
    pending=[dict(seed=2026,fold="pooled",arm=arm,point=pt,status="pending") for arm in ["S1a","S1b"] for pt in ["fp130","fp100","raw050"]]
    write_table(reports/"matrix_2x2.csv",race+pending)
    write_table(reports/"race_live.csv",race)
    write_table(reports/"m2_activity.csv",[dict(seed=2026,fold=f,arm=arm,participating_peaks=0,status="editor_off") for f in range(4) for arm in ["S0","S0p"]])
    write_json(a.run/"ANCHORS_PASS.json",dict(seed=2026,anchor_rows=8,metrics=6,scored_specimens=160,changed_donors=47,
        historic_band_delta_fp=float(summary.iloc[1].delta_macro_fp),fixed_amp_control="same frozen donor and amplitude; exact zero diff"))
    print(summary[["band","tp_ref","tp_cand","fp_ref","fp_cand","delta_macro_fp"]].to_string(index=False))
if __name__=="__main__": main()
