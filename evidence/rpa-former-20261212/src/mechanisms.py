"""Pre-specified fixed-donor counterfactuals. These diagnostic arms do not enter method selection."""
import csv,json,numpy as np
from base import *
from front import getlib
import menu as physical
def run(f):
    d=corpus();l=getlib(f,"outer");l.fit_all();ids=np.array(l.scope["query"])
    arms=["R0","neutral","R0a","R1","R2"]
    ys=np.zeros((len(arms),5,len(ids),625),"f");rows=[];mappings=[]
    orig=physical.push
    def instrument(real,mask,delta):
        out=orig(real,mask,delta);changed=out-real
        errs.append((abs(out.sum()-real.sum()),abs(delta).max(),np.diff(RAMAN+delta).min(),np.max(abs(changed[RAMAN<=374])),float(np.min(out))))
        return out
    physical.push=instrument
    for k,a in enumerate(arms):
        clean={}
        for c,cond in enumerate(COND):
            for n,i in enumerate(ids):
                h=d["half"][i];gain=d["gain"][f,0,h];x=d["x"][3,c,i];m=d["mask"][c,i]
                pool=l.query(3,c,i,a);ds=physical.donors(d,pool);errs=[]
                if a==json.loads((CFG/f"front{f}.json").read_text())["selected"]:
                    qual=[0]*4
                    _,_,_,_,_,best,ds=physical.menu(x,m,pool,d,gain,d["B"][c,i],d["cuts"][f,0,h,0],qual)
                else:best=physical.primary(x,m,ds)
                spec,act=physical.aligned(ds,best,2,d["cuts"][f,0,h,0]);pred=gain*spec+.1*d["B"][c,i]
                ys[k,c,n]=pred;don=d["ids"][pool["j"][0]];raw=float(pool["raw"][0])
                if c==0:clean[i]=don
                row=dict(fold=f,arm=a,condition=cond,i=i,sample_id=d["ids"][i],species=d["species"][i],donor=don,changed=int(don!=clean[i]),amplitude=pool["amp"][0],raw_log_amp=raw,floor=raw<=np.log(.025),ceiling=raw>=np.log(2),gain=gain,align_band=act[4] if act else 0,align_step=act[5] if act else 0,sparse_density=pool["sparse"],fallback=pool["fallback"])
                row.update({"z"+str(j+1):z for j,z in enumerate(pool["z"][0])});row.update({"term"+str(j+1):z for j,z in enumerate(pool["terms"][0])})
                rows.append(row)
                if errs:
                    vals=np.array(errs)
                    mappings.append(dict(fold=f,method=a,condition=cond,id=d["ids"][i],maps=len(errs),area_error=vals[:,0].max(),max_shift=vals[:,1].max(),min_grid_spacing=vals[:,2].min(),blind_leak=vals[:,3].max(),min_intensity=vals[:,4].min()))
    for name,items in [("mechanisms",rows),("transport",mappings)]:
        with (T/f"{name}{f}.csv").open("w",newline="") as fh:
            w=csv.DictWriter(fh,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    write(C/f"release_diagnostic{f}.npz",ids=d["ids"][ids],arms=np.array(arms),pred=ys)
    print("five fixed diagnostic arms",f,flush=True)
