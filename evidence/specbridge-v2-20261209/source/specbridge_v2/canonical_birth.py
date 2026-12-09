"""Audit a birth switch on one immutable component cache, at existing release thresholds."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .release import Composer, OFF, adjust, block, subset
from .scoring import AXIS, Roster, paired, write_json, write_table


def threshold(x):
    return OFF if x in (None,"ALL_OFF") else float(x)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","bundle"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--arm",choices=["S3a","S3b"],required=True)
    a=p.parse_args()
    roster=Roster(a.bundle)
    dest=a.run/"aux/seed-2026"/("canonical-"+a.arm)
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]; summaries=[]
    for point in ("fp130","fp100","raw050"):
        on=np.empty((160,625));off=np.empty_like(on); seen=[]
        for f in range(4):
            report=a.run/"reports/seed-2026"/a.arm/f"fold{f}"
            src=a.run/"main/seed-2026"/a.arm/f"fold{f}"/"outer/components_correct.npz"
            components=block(src)
            check=json.loads((report/"frozen.json").read_text())
            idx=roster.indices(components["sample_id"]); seen.extend(idx)
            with np.load(report/point/"correct.npz",allow_pickle=False) as z:
                original=z["pred"]; assert np.array_equal(z["sample_id"],components["sample_id"])
            with np.load(report/point/"same_weights_birth_off.npz",allow_pickle=False) as z:
                prior=z["pred"]; assert np.array_equal(z["sample_id"],components["sample_id"])
            biases={int(item["score_half"]):item["light_refit_bias"] for item in check["light_fits"]}
            for half in (0,1):
                loc=components["score_half"]==half
                builder=Composer(adjust(subset(components,loc),biases[half]))
                frozen=check["decisions"][str(half)][point]
                td,tb=threshold(frozen["td"]),threshold(frozen["tb"])
                utility=threshold(frozen.get("utility_floor",0))
                yes,_=builder.render(td,tb,variant="correct",utility_floor=utility,details=True)
                no,_=builder.render(td,OFF,variant="correct",utility_floor=utility,details=True)
                if not np.array_equal(yes,original[loc]):
                    raise ValueError(f"Stored published release diverged for {a.arm}, fold {f}, {point}, half {half}")
                indices=idx[loc];on[indices]=yes;off[indices]=no
                for sid,di,dn in zip(components["sample_id"][loc],
                                     np.max(np.abs(no-prior[loc]),axis=1),np.max(np.abs(yes-no),axis=1)):
                    rows.append(dict(sample_id=sid,fold=f,half=half,point=point,
                                     canonical_vs_separate_forward_off_max_abs=di,
                                     same_component_on_vs_off_max_abs=dn,correct_replay_exact=True))
        if sorted(seen)!=list(range(160)):raise ValueError("Incomplete four-fold roster")
        idx=np.arange(160);s,t,u=roster.measure(idx,off);ss,tt,uu=roster.measure(idx,on)
        result,_=paired(t,tt,s,ss,u,uu)
        summaries.append(result.assign(point=point))
        np.savez_compressed(dest/(point+".npz"),pred_off=off,pred_correct=on,sample_id=roster.ids,
                            species=roster.species,fold=roster.folds,raman_axis=AXIS)
    write_table(dest/"spectrum_checks.csv",rows)
    write_table(dest/"paired.csv",pd.concat(summaries))
    write_json(dest/"DONE.json",dict(arm=a.arm,seed=2026,parameter_updates=0,refits=0,folds=4,
               only_change="tb=ALL_OFF on original correct component cache",correct_release_replay_exact=True))


if __name__=="__main__":main()
