"""Compile target-free candidate menus; construct training labels in a separate function."""
import numpy as np
from functools import lru_cache
from scipy.optimize import linear_sum_assignment
from base import *
from front import getlib,quality
from selection import obs_qual
from menu import menu,perm_features,primary,aligned,historic,donors
@lru_cache(8)
def cal_background(f,stream=2):
    name="backgroundfit" if stream==0 else "background"
    z=read(C/f"{name}{f}.npz");return dict(zip(z["indices"],z["B"]))
def sparse_perms(ids,f):
    d=corpus();s=d["species"][ids];out=[]
    for seed in (3571,5779,7979):
        rr=np.random.default_rng(seed+f);cost=rr.random((len(ids),len(ids)))+100*(s[:,None]==s[None,:])
        a,b=linear_sum_assignment(cost)
        if np.any(s[a]==s[b]):raise ValueError("foreign permutation not feasible")
        out.append(dict(zip(ids[a],ids[b])))
    return out
def make_scope(f,scope,stream,arm,gain,cut,point=0,h=0,selection=None,with_perm=False,controls=False,lib=None,ids=None):
    d=corpus();lib=lib or getlib(f,scope);v={"R0":0,"R0a":0,"R1":1,"R2":2}[arm]
    if arm!="R0":lib.fit_all((0,v) if v else (0,))
    ids=np.asarray(lib.scope["query"] if ids is None else ids,int);perms=sparse_perms(ids,f) if with_perm else []
    selected=set(ids if selection is None else selection)
    ext=stream<0;out=[]
    for c in (range(1) if ext else range(5)):
        for i in ids:
            if i not in selected:continue
            if ext:
                dat=lib.external_data;x=dat["x"][i];m=dat["mask"][i];rr=dat["rough"][i];bg=dat["B"][i]
            else:
                x=d["x"][stream,c,i];m=d["mask"][c,i];rr=quality()["rough"][stream,c,i]
                bg=lib.old["lp"] if scope!="outer" else (cal_background(f,stream)[i][c-3] if stream in (0,2) and c>=3 else d["B"][c,i])
            pool=lib.query(stream,c,i,arm)
            qual=obs_qual(x,m,rr,lib.rough_cut)
            ys,ws,meta,feature,recipes,best,ds=menu(x,m,pool,d,gain,bg,cut,qual)
            n=len(ys);j=np.asarray(pool["j"],int);ns=len(j)
            if n>18:raise AssertionError("action budget")
            features=[feature]
            for pm in perms:
                other=pm[i];px=d["x"][stream,c,other];mm=d["mask"][c,other]
                oq=obs_qual(px,mm,quality()["rough"][stream,c,other],lib.rough_cut)
                features.append(perm_features(px,mm,oq,ds,meta,feature,recipes))
            ps=np.zeros((18,625),"f");win=np.zeros_like(ps)
            ps[:n]=ys;win[:n]=ws;ps[n:]=ys[0]
            fe=np.zeros((len(features),18,18),"f");fe[:,:n]=np.asarray(features)
            mm=np.zeros((18,4),np.int16);mm[:n]=meta
            donor=np.zeros(5,np.int16);donor[:ns]=j
            # Mark a dummy neural slot only for the rare background-only case; its sole legal action is identity.
            sid=np.arange(5)<max(1,ns)
            quality_scores=[float(pool["dist"]),qual[1],rr,0.,0.,float(pool["fallback"])]
            if ns:
                from physics import correlation,raman_ir,ZERO
                q,qm=raman_ir(x,m);(di,dm),ym,_,_=ds[0]
                _,act=aligned(ds,best,2,cut)
                st=correlation(q,qm,di,dm,ZERO,0,ym&dm) if act is None else act[3]
                quality_scores[3:5]=[st[2],st[0]]
            row=dict(i=i,c=c,x=log_channels(x,m),donor=donor,slots=sid,legal=np.arange(18)<n,meta=mm,feat=fe,ys=ps,w=win,quality=quality_scores,perm=np.array([p[i] for p in perms],int),raw=pool["raw"][0] if ns else np.nan)
            if controls:
                native=pool if arm=="R0" else lib.query(stream,c,i,"R0")
                d0=ds if arm=="R0" else donors(d,native)
                x0=primary(x,m,d0,(1,2))
                cuts=dat["cuts"][point] if ext else d["cuts"][f,point,h]
                log,_=aligned(d0,x0,2,cuts[0]);lin,_=aligned(d0,x0,1,cuts[1])
                base=gain*log+.1*bg;linear=gain*lin+.1*bg;hist=historic(x,m,d0,gain,bg)
                if ext:
                    ck=dat["challenger"]
                    chal=hist if ck=="historical27" else gain*aligned(d0,x0,2 if ck=="single_log" else 1,cuts[2])[0]+.1*bg
                else:chal=hist if f!=1 else gain*aligned(d0,x0,1,cuts[2])[0]+.1*bg
                lp=lib.old.get("lp",bg)
                row["controls"]=np.asarray([base,linear,hist,chal,base+.1*(lp.astype(float)-bg),ys[0]+.1*(lp.astype(float)-bg)],"f")
            out.append(row)
    return {k:np.stack([z[k] for z in out]) for k in out[0]}
def labels(ex):
    # This is the only candidate-label path. Call only for permitted training, validation or calibration queries.
    d=corpus();I=ex["i"];cc=ex["c"]
    met=np.zeros((len(I),18,4),float)
    for k,i in enumerate(I):
        idx=np.flatnonzero(ex["legal"][k])
        met[k,idx]=[measure(i,p) for p in ex["ys"][k,idx]]
    U=np.zeros((len(I),18),"f");weight=np.zeros(len(I),"f")
    ss=d["species"][I]
    for sp in np.unique(ss):
        for c in np.unique(cc):
            idx=np.flatnonzero((ss==sp)&(cc==c));n=len(idx)
            if n==0:continue
            base=met[idx,0,:3].sum(0)
            def fval(counts):
                a,b,fn=np.moveaxis(counts,-1,0);den=2*a+b+fn
                return np.divide(2*a,den,out=np.ones_like(a),where=den>0)
            delta=met[idx]-met[idx,:1]
            U[idx]=(fval(base+delta[:,:,:3])-fval(base))/.02-delta[:,:,3]/(.002*n)-1.5*delta[:,:,1]/n
            weight[idx]=CW[c]/n
    U[~ex["legal"]]=0
    if not np.all(U[:,0]==0):raise ValueError("identity utility")
    return met,U,weight
def combine(exs):
    return {k:np.concatenate([e[k] for e in exs]) for k in exs[0]}
