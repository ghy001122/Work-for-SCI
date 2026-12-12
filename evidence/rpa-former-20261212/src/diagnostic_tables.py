"""Score fixed scientific counterfactuals and compile their operating denominators."""
import json
import numpy as np
import pandas as pd
from base import *
from score_internal import group,add_top,summary
from physpec_bridge.geometry import peak_records
def run():
    d=corpus();allrows=[]
    for f in range(4):
        t=pd.read_csv(T/f"mechanisms{f}.csv");z=read(C/f"release_diagnostic{f}.npz")
        ixs={s:i for i,s in enumerate(d["ids"])};jxs={s:i for i,s in enumerate(z["ids"])}
        for row in t.to_dict("records"):
            i=ixs[row["sample_id"]];p=z["pred"][list(z["arms"]).index(row["arm"]),COND.index(row["condition"]),jxs[row["sample_id"]]]
            tp,fp,fn,e=measure(i,p);recs=peak_records(p,d["ym"][i],.10)
            row.update(tp=int(tp),fp=int(fp),fn=int(fn),rmse=e,zero=tp+fp==0,median_prominence=np.median([v.prominence for v in recs]) if recs else np.nan,observed_top_prominence=max([v.prominence for v in recs],default=np.nan))
            allrows.append(row)
    sm=pd.DataFrame(allrows);sm.to_csv(T/"amplitude_specimens.csv",index=False);stats=[]
    for (arm,c),ss in sm.groupby(["arm","condition"]):
        for f in [0,1,2,3,"all"]:
            g=ss if f=="all" else ss[ss.fold==f];sp=g.groupby("species");tp=sp.tp.sum();fp=sp.fp.sum();fn=sp.fn.sum()
            z=dict(arm=arm,condition=c,fold=f,n=len(g),n_species=g.species.nunique(),switch_n=g.changed.sum(),floor_n=g.floor.sum(),ceiling_n=g.ceiling.sum(),zero_n=g.zero.sum(),macro_f1=(2*tp/(2*tp+fp+fn)).fillna(1).mean(),rmse=sp.rmse.mean().mean(),actual_fp=(fp/sp.size()).mean(),tp=g.tp.sum(),fp=g.fp.sum(),median_amp=g.amplitude.median(),median_log_amp=g.raw_log_amp.median(),median_prominence=g.median_prominence.median(),prominence_threshold=.10)
            z.update({"median_"+col:g[col].median() for col in [f"{var}{i}" for var in ("z","term") for i in range(1,8)]})
            stats.append(z)
    # R0a and neutral change the scale only: same selected donor, alignment band and step.
    keys=["sample_id","condition"];ref=sm[sm.arm=="R0"].set_index(keys)
    for k in ("R0a","neutral"):
        v=sm[sm.arm==k].set_index(keys).loc[ref.index]
        for col in ("donor","align_band","align_step"):
            if not np.array_equal(v[col],ref[col]):raise ValueError("counterfactual changed "+col)
    tab=pd.DataFrame(stats);tab.to_csv(T/"step1_amplitude_diagnostic.csv",index=False)
    selected=pd.concat([pd.read_csv(T/f"frontend_scores{f}.csv") for f in range(4)],ignore_index=True)
    selected["section"]="training_frontend";selected=selected.rename(columns={"arm":"method"})
    diag=tab[tab.fold=="all"].copy().rename(columns={"arm":"method"});diag["section"]="fixed_frontend"
    pair=pd.read_csv(T/"paired_contrasts.csv").rename(columns={"arm":"method","kind":"section"})
    trans=pd.concat([pd.read_csv(T/f"transport{f}.csv") for f in range(4)],ignore_index=True)
    geom=trans.groupby(["method","condition"]).agg(n_maps=("maps","sum"),area_error=("area_error","max"),max_shift=("max_shift","max"),min_grid_spacing=("min_grid_spacing","min"),blind_leak=("blind_leak","max"),min_intensity=("min_intensity","min")).reset_index();geom["section"]="physical_transport"
    if geom.area_error.max()>1e-8 or geom.blind_leak.max()!=0 or geom.min_grid_spacing.min()<=0:raise ValueError("physical map invariant failed")
    branches=[]
    for f in range(4):
        v=json.loads((CFG/f"comb{f}.json").read_text())
        branches.append(dict(section="combination_probe",method="real_vs_strongest",fold=f,estimate=v["delta_mixed_f1"],snr10_delta=v["snr10_delta"],positive_species=v["positive_species"],promoted=v["promote"]))
        fr=json.loads((CFG/f"front{f}.json").read_text());branches.append(dict(section="conditional_denoiser",method="R3",fold=f,promoted=fr["r3_trigger"],reason=fr["r3_state"]))
    benchfile=T/"native_batch1.json"
    bench=pd.DataFrame(json.loads(benchfile.read_text())).drop(columns="times").rename(columns={"arm":"method"}) if benchfile.exists() else pd.DataFrame()
    if len(bench):bench["section"]="cold_process_native_batch1"
    new=sm.groupby(["fold","arm","condition"]).size();assert new.min()>0
    pd.concat([selected,diag,pair,geom,pd.DataFrame(branches),bench],ignore_index=True).to_csv(T/"table3_physics_ablation_efficiency.csv",index=False)
    print(tab[(tab.fold=="all")&tab.arm.isin(["R0","R0a"])][["arm","condition","floor_n","ceiling_n","zero_n","macro_f1","tp","fp"]].to_string(index=False),flush=True)
if __name__=="__main__":run()
