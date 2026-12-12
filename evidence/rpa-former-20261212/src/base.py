"""Study paths, measured-axis scoring and species aggregation."""
from pathlib import Path
import sys,os,json
import numpy as np
from functools import lru_cache
RUN=Path(__file__).resolve().parents[1]
C=RUN/"cache"; T=RUN/"tables"; CFG=RUN/"configs"; CK=RUN/"checkpoints"
sys.path.insert(0,str(RUN/"src/vendor"))
from physpec_bridge.geometry import Truth,RAMAN,IR,spans
from physics import log_channels,raman_ir
COND=("clean","mask10","mask25","snr20","snr10")
CW=np.array([.6,.1,.1,.1,.1]); JW=np.array([.5,.125,.125,.125,.125])
DG=np.r_[0,.01,.03,.07,.15,.3,1,np.inf]; EG=np.r_[0,.25,.5,1,np.inf]
def read(p):
    with np.load(p,allow_pickle=False) as a:return dict(a)
def write(p,**kw):
    p=Path(p); tmp=p.with_suffix(".tmp"+str(os.getpid()))
    with tmp.open("wb") as f:np.savez_compressed(f,**kw)
    os.replace(tmp,p)
def js(p,obj):
    def scalar(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v))
    p=Path(p);tmp=p.with_suffix(".tmp"+str(os.getpid()));tmp.write_text(json.dumps(obj,default=scalar,indent=2),encoding="utf8");os.replace(tmp,p)
@lru_cache(None)
def corpus():return read(C/"inputs2026.npz")
@lru_cache(None)
def scopes():return json.loads((C/"scopes.json").read_text())
def measure(i,p):
    tr=truth(i);m=tr.evaluate(p);return np.array([m[0],m[1],sum(len(t) for l,r,t in tr.sections)-m[0],np.sqrt(m[2])])
@lru_cache(None)
def truth(i):
    d=corpus();return Truth(d["y"][i],d["ym"][i])
def stat(metrics,species):
    _,ix,n=np.unique(species,return_inverse=True,return_counts=True)
    tp,fp,fn,e=np.stack([np.bincount(ix,weights=x) for x in np.asarray(metrics).T])
    den=2*tp+fp+fn
    return dict(f1=np.where(den>0,2*tp/np.maximum(den,1),1).mean(),rmse=(e/n).mean(),fp=(fp/n).mean(),recall=np.nanmean(np.divide(tp,tp+fn,out=np.full_like(tp,np.nan),where=tp+fn>0)),tp=tp.sum(),zero=np.mean(np.asarray(metrics)[:,:2].sum(1)==0))
def mixed(groups):
    return sum(w*(g["f1"]/.02-g["rmse"]/.002) for w,g in zip(JW,groups))
def top(ids,p,official=False):
    d=corpus();ids=np.array(ids,int);sp=d["species"][ids]
    gallery=np.array([min(np.flatnonzero(sp==s),key=lambda k:d["ids"][ids[k]]) for s in sorted(set(sp))])
    queries=np.flatnonzero(d["gallery_query"][ids]) if official else np.setdiff1d(np.arange(len(ids)),gallery)
    if len(queries)==0:return np.nan
    m=d["ym"][ids[gallery]].all(0);g=d["y"][ids[gallery]][:,m].astype(float)
    if not m.any() or (np.linalg.norm(g,axis=1)==0).any():return np.nan
    g/=np.linalg.norm(g,axis=1)[:,None]; scores=np.asarray(p)[queries][:,m]@g.T
    hit=sp[gallery[scores.argmax(1)]]==sp[queries]
    return float(np.mean([hit[sp[queries]==s].mean() for s in np.unique(sp[queries])]))
def mixed_stats(metrics,ids):
    return [stat(z,corpus()["species"][ids]) for z in metrics]
