"""Instantiate the original challenger selection rule on legitimate full-cohort cross-reads."""
import json
import numpy as np
from base import *
from menu import historic,donors
def eligible(meta,p,kind,scope):
    j,b,k,step=meta.T
    valid=(j<p)&((b!=0) if scope=="bands" else (b==0))&np.isin(k,[0,{"zero":0,"linear":1,"log":2}[kind]])
    valid[0]=True;return valid
def main():
    old=RUN.parent/"LogPhyMoE-Sprint";d=corpus();release=json.loads((old/"configs/final_lock.json").read_text())["release"]
    options=[(p,k,"bands") for p in (1,5) for k in ("zero","linear","log")]+[(1,k,"whole") for k in ("linear","log")]
    histkey=(1,"historical27","whole");opts=options+[histkey];S=len(d["ids"]);mat=np.zeros((2,len(opts),len(DG),S,4));cutids={}
    for i in range(S):
        f=int(d["fold"][i]);h=int(d["half"][i]);root=old/"cache/seed2026"/f"fold{f}"/"outer"
        name=f"fp130_h{h}_i{i:03}.npz";a=read(root/"source"/name);Y=read(root/"spectra"/name)["pred"]
        coef=float(a["gain"]);bg=.1*a["background"].astype(float);base=(Y-bg)/coef;feat=a["features"][:,0,:2].mean(1)
        j=int(a["donors"][0]);ym=d["ym"][j];val=d["y"][j,ym].astype(float)
        amp=(a["anchor_donor"][ym]@val)/(val@val)
        from physics import raman_ir
        ds=[(raman_ir(d["ir"][j],d["im"][j]),ym,a["anchor_donor"],amp*np.where(ym,d["y"][j],0).astype(float))]
        for pt,tag in enumerate(["fp130","fp100"]):
            gain=.9*release[tag]["g"]*release[tag]["c_base"];spec=base*gain+bg;M={}
            for k,(p,kind,s) in enumerate(opts):
                if kind=="historical27":
                    y=historic(d["ir"][i],d["im"][i],ds,gain,a["background"]);mat[pt,k,:,i]=measure(i,y);continue
                leg=eligible(a["meta"],p,kind,s);u=int(np.argmax(np.where(leg,feat,-np.inf)))
                for c,v in enumerate(DG):
                    idx=u if feat[u]>v else 0
                    if idx not in M:M[idx]=measure(i,spec[idx])
                    mat[pt,k,c,i]=M[idx]
    groups=[stat(ms,d["species"]) for ms in mat[0,:,0]]
    ok=[k for k,v in enumerate(groups) if v["fp"]<=1.3]
    obj=lambda g:g["f1"]/.02-g["rmse"]/.002
    at=max(ok or range(len(opts)),key=lambda k:((0 if ok else -groups[k]["fp"]),obj(groups[k]),groups[k]["recall"],-groups[k]["fp"]))
    cuts=[]
    for pt,budget in enumerate((1.3,1.0)):
        selected=[]
        for which in [(1,"log","bands"),(1,"linear","bands"),opts[at]]:
            z=opts.index(which);g=[stat(x,d["species"]) for x in mat[pt,z]];allowed=[k for k in range(len(g)) if g[k]["fp"]<=budget]
            best=max(allowed or range(len(g)),key=lambda k:((0 if allowed else -g[k]["fp"]),obj(g[k]),g[k]["recall"],-g[k]["fp"],DG[k]));selected.append(DG[best])
        cuts.append(selected)
    js(CFG/"full_controls.json",dict(selection="FP feasibility then Q, recall, lower FP on original unthresholded crossfit identities",candidate=opts[at],options=opts,metrics=groups,cuts=cuts,release=release))
    print("full challenger",opts[at],cuts,flush=True)
if __name__=="__main__":main()
