"""Predeclared fixed-spectrum and event re-rendered FROC scans, including actual working points."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .release import Composer,adjust,block,scan_path,subset
from .scoring import summarize,write_table


def value(x):
    return float("inf") if x=="ALL_OFF" else float(x)


def build(roster,run,arm,seed,variant="registered"):
    model=run/f"main/seed-{seed}"
    report=run/f"reports/seed-{seed}"
    if variant!="registered":
        if variant!="swap_repair":model=model/variant
        report=report/variant
    root=model/arm; dest=report/arm
    portable=run/"provenance/froc_components"/f"seed-{seed}"/arm
    table=[]
    for point in ("fp130","fp100"):
        with np.load(dest/point/"correct/published.npz",allow_pickle=False) as z:
            frozen=z["pred"].copy(); indexes=roster.indices(z["sample_id"])
        with np.load(dest/point/"full_budget_donor_only/published.npz",allow_pickle=False) as z:
            donor_idx=roster.indices(z["sample_id"])
            if not np.array_equal(np.sort(donor_idx),np.sort(indexes)):
                raise ValueError("Full-budget donor control does not match the FROC roster")
            sample,_,_=roster.measure(donor_idx,z["pred"],ledger=False)
            _,donor_metrics=summarize(sample)
        table.append(dict(curve="full_budget_donor_only",seed=seed,arm=arm,point=point,step=-1,
                          prominence=.1,frozen=False,**donor_metrics))
        for k in range(2,31):
            sample,_,_=roster.measure(indexes,frozen,ledger=False,prominence=k/100)
            _,m=summarize(sample)
            table.append(dict(curve="fixed_spectrum",seed=seed,arm=arm,point=point,step=k,prominence=k/100,frozen=(k==10),**m))
        halves=[]
        for f in range(4):
            source=root/f"fold{f}/outer/components_correct.npz"
            if not source.is_file():source=portable/f"fold{f}/components_correct.npz"
            data=block(source)
            d=json.loads((dest/f"fold{f}/frozen.json").read_text())
            for h in range(2):
                chosen=d["decisions"][str(h)][point]
                row=subset(data,data["score_half"]==h)
                bias=next(entry["light_refit_bias"] for entry in d["light_fits"] if entry["score_half"]==h)
                cp=Composer(adjust(row,bias))
                path=list(scan_path(value(chosen["td"]),value(chosen["tb"])))
                halves.append((roster.indices(row["sample_id"]),cp,path,value(chosen.get("utility_floor",0.))))
        cache={}
        for k in range(64):
            samples=[]; arrays=[]
            for j,(idx,composer,path,floor) in enumerate(halves):
                td,tb=path[k]; key=(j,td,tb)
                if key not in cache:
                    pred=composer.render(td,tb,utility_floor=floor)
                    cache[key]=roster.measure(idx,pred,ledger=False)[0]
                    if k==42:
                        lookup={v:i for i,v in enumerate(indexes)}
                        if not np.array_equal(pred,frozen[[lookup[i] for i in idx]]):
                            raise ValueError("FROC frozen point not the actual release")
                elif k==42:
                    pred=composer.render(td,tb,utility_floor=floor)
                    lookup={v:i for i,v in enumerate(indexes)}
                    if not np.array_equal(pred,frozen[[lookup[i] for i in idx]]):raise ValueError("Frozen point mismatch")
                samples.append(cache[key])
            _,m=summarize(pd.concat(samples))
            table.append(dict(curve="event_rerender",seed=seed,arm=arm,point=point,step=k,prominence=.1,frozen=k==42,**m))
    write_table(dest/"froc_source.csv",table)
    return table
