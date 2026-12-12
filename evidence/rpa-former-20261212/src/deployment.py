"""Fit the single full88 model and freeze all control and risk thresholds on internal cross-reads."""
import json
import numpy as np
import torch
from base import *
from front import getlib
from examples import make_scope,combine,labels
from training import fit_model,assess
from release import load_net,values,risk,margin
def run():
    d=corpus();policy=json.loads((CFG/"full_controls.json").read_text())
    trained=[json.loads((CFG/f"training{f}.json").read_text()) for f in range(4)]
    votes=[z["front"] for z in trained];front=max(["R0","R0a","R1","R2"],key=lambda k:votes.count(k))
    schedule=[z["schedules"]["F"] for z in trained];recipe=max(["A","B"],key=lambda k:sum(x[0]==k for x in schedule));ep=int(np.floor(np.median([x[1] for x in schedule])+.5))
    if policy["candidate"]!=[1,"log","bands"]:raise RuntimeError("different full challenger needs its original menu")
    folds=[];receipts={};rr=[]
    for pt,tag in enumerate(("fp130","fp100")):
        release=policy["release"][tag];gain=.9*release["g"]*release["c_base"];cut=policy["cuts"][pt][0];cross=[];mixedvals=[];metrics=[]
        for f in range(4):
            l=getlib(f,"outer")
            if pt==0:folds.append(make_scope(f,"outer",0,front,gain,cut,lib=l))
            e=make_scope(f,"outer",2,front,gain,cut,lib=l)
            v=values({"F":load_net(f,"F")},e)["F"];met=labels(e)[0]
            cross.append({k:e[k] for k in ("i","c","legal","quality")});mixedvals.append(v);metrics.append(met)
        ex=combine(cross);vv=np.concatenate(mixedvals);mm=np.concatenate(metrics)
        cal=assess(ex,mm,vv,EG,[1.3,1.][pt]);g=margin(vv,ex["legal"],cal["cut"]);valid=g[np.isfinite(g)&(g>0)];s=float(np.median(valid)) if len(valid) else 1.
        ranks=np.empty((len(vv),6))
        for f in range(4):
            l=getlib(f,"outer");ix=d["fold"][ex["i"]]==f;sub={k:v[ix] for k,v in ex.items()}
            ranks[ix]=risk(sub,vv[ix],cal["cut"],s,l.q["donorrough"][l.fit])
        half=float(np.median(ranks[ex["c"]==0,0]));receipts[tag]=dict(gain=gain,align=cut,edit=cal["cut"],scale=s,risk_cut=half,calibration=cal)
    ex=combine(folds);sup=labels(ex);state,_,hist=fit_model(4,"F",recipe,ex,sup,None,ep)
    torch.save(state,CK/"locked_4_F.pt")
    js(CFG/"deployment.json",dict(front=front,fit_n=160,fit_species=88,recipe=recipe,epochs=ep,history=hist,point=receipts,original_control=policy["candidate"],parameters=state["parameters"],cut_source="four held species folds, independent calibration noise; full-cohort policy applied to each held query before calibration"))
    print("full88 locked",front,recipe,ep,flush=True)
