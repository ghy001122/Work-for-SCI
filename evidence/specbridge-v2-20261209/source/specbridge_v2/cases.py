"""Deterministically select both improved and degraded development cases, and retain underlying spectra."""
from pathlib import Path
import numpy as np
import pandas as pd
from .scoring import AXIS,write_table


def build(r,run,seed,arm,variant,simple):
    key=run/f"reports/seed-{seed}"
    folder=(key if variant=="registered" else key/variant)/arm/"fp130/correct"
    with np.load(folder/"published.npz",allow_pickle=False) as z:
        ids=z["sample_id"];idx=r.indices(ids);n=z["pred"].copy()
    with np.load(run/"anchors_2026"/simple/"amplitude_fp130.npz",allow_pickle=False) as z:
        order={s:i for i,s in enumerate(z["sample_id"])}
        b=z["pred"][[order[s] for s in ids]]
    a,at,_=r.measure(idx,b);c,ct,_=r.measure(idx,n)
    j=a.merge(c,on=["sample_id","species","fold"],suffixes=("_simple","_neural"),validate="one_to_one")
    j["net_tp"]=j.tp_neural-j.tp_simple;j["extra_fp"]=j.fp_neural-j.fp_simple;j["delta_rmse"]=j.rmse_neural-j.rmse_simple
    # Fixed order: net true peaks, false-peak cost, RMSE change, stable specimen ID.
    order=["net_tp","extra_fp","delta_rmse","sample_id"]
    good=j.sort_values(order,ascending=[False,True,True,True]).iloc[0]
    bad=j[j.sample_id!=good.sample_id].sort_values(order,ascending=[True,False,False,True]).iloc[0]
    out=key/"paired_cases";write_table(out/"all_specimens.csv",j)
    selected=[]
    for label,row in (("most_net_tp_gained",good),("most_net_tp_lost",bad)):
        sid=row.sample_id;i=int(np.flatnonzero(ids==sid)[0]);pos=idx[i]
        selected.append(dict(selection=label,**dict(row)))
        write_table(out/f"{label}.csv",pd.DataFrame(dict(raman_cm=AXIS,truth_valid=r.table["raman_mask"][pos],
                    measured_raman=r.table["raman"][pos],neural=n[i],simple=b[i])))
    write_table(out/"selection.csv",selected)
