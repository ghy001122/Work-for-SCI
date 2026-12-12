"""Transport the observed donor component and expose real anchor-relative candidate spectra."""
import numpy as np
from base import RAMAN,IR
from physics import WINDOW,ZERO,raman_ir,support_window,deformation,push,correlation
from historical_27 import build_warps,peak_component
def oneband(q,qm,di,dm,ym,common,band,kinds):
    win=support_window(qm&common&(RAMAN>374)&(RAMAN<1428),band)
    score0=correlation(q,qm,di,dm,ZERO,band,common)
    candidates={}
    area=(win>0)
    valid=qm&common&(WINDOW[band]>.02)
    if valid.sum()<32 or np.sum(valid[1:]&valid[:-1])<8 or not area.any():return win,score0,candidates
    for kind in kinds:
        best=None
        for k in (-1,1,-2,2,-3,3):
            shift=deformation(win,k,kind)
            if shift is None or not np.any(shift):continue
            stat=correlation(q,qm,di,dm,shift,band,common)
            det=(np.asarray((stat[:2]-score0[:2])*min(stat[2],score0[2]),np.float32).mean()).item()
            key=(-det,abs(np.float32(np.median(shift[area])/24)),band,kind,k)
            if best is None or key<best[0]:best=(key,shift,stat,k)
        if best:candidates[kind]=best
    return win,score0,candidates
def donors(d,pool):
    return [(raman_ir(d["ir"][j],d["im"][j]),d["ym"][j],a*np.where(d["ym"][j],d["y"][j],pool["mean"]).astype(float),a*np.where(d["ym"][j],d["y"][j],0).astype(float)) for j,a in zip(pool["j"],pool["amp"])]
def primary(x,m,ds,kinds=(2,)):
    q,qm=raman_ir(x,m)
    if not len(ds):return {}
    (di,dm),ym,filled,real=ds[0]; common=dm&ym
    best={}
    for band in (1,2):
        win,base,opts=oneband(q,qm,di,dm,ym,common,band,kinds)
        for kind,(key,delta,stat,k) in opts.items():
            if kind not in best or key<best[kind][0]:
                transported=push(real,ym,delta)-real
                if not np.any(transported*WINDOW[band]*common):continue
                best[kind]=(key,filled+transported*WINDOW[band]*common,win,stat,band,k,delta)
    return best
def aligned(ds,best,kind,cut):
    if not len(ds):return np.zeros(625),None
    if kind in best and -best[kind][0][0]>cut:return best[kind][1],best[kind]
    return ds[0][2],None
def historic(x,m,ds,gain,bg):
    if not ds:return .1*bg
    (di,dm),ym,filled,real=ds[0];q,qm=raman_ir(x,m)
    a=gain*filled+.1*bg
    ys,sc,err,_=build_warps(RAMAN,ym&qm&dm,q,di,gain*peak_component(real,ym),a,a)
    return ys[int(np.argmax(sc))]
def menu(x,m,pool,d,gain,bg,cut,quality,do_menu=True,kinds=(2,)):
    ds=donors(d,pool);best=primary(x,m,ds,kinds);a,action=aligned(ds,best,2,cut)
    anchor=gain*a+.1*bg;ys=[anchor];ws=[np.zeros(625)];meta=[[0,0,0,0]]
    q,qm=raman_ir(x,m)
    quality=list(quality);features=[np.zeros(18)];recipe=[(0,0,ZERO,None)]
    if not len(ds):return ys,ws,meta,features,recipe,best,ds
    (pi,pm),pym,pfilled,preal=ds[0]
    def item(y,w,slot,band,kind,k,delta,corr,ref,common):
        if any(np.array_equal(y,existing) for existing in ys):return
        if np.any(y<-1e-9) or np.any(y[w==0]!=anchor[w==0]) or np.any(y[RAMAN<=374]!=anchor[RAMAN<=374]):raise ValueError("candidate outside legal window")
        dsup=min(corr[2],ref[2]);change=(corr[:2]-ref[:2])*dsup
        feat=[*change,*corr,slot/4,band/2,kind/2,k/3,np.mean(abs(delta))/24,
              common.mean(),(ds[slot][1]).mean(),np.mean(np.abs(y-anchor)),np.sqrt(np.mean((y-anchor)**2)),*quality]
        ys.append(y);ws.append(w);meta.append([slot,band,kind,k]);features.append(feat)
    if not do_menu or pool["fallback"]:return ys,ws,meta,features,recipe,best,ds
    if action is not None:
        _,_,w,stat,b,k,shift=action;common=pm&pym
        # Transported mass can enter a bin adjacent to the mathematical taper boundary.
        old=gain*pfilled+.1*bg;wa=np.maximum(w,(old!=anchor).astype(float))
        base=correlation(q,qm,pi,pm,ZERO,b,common)
        item(old,wa,0,b,0,0,ZERO,base,stat,common)
        if len(ys)>1:recipe.append((0,b,ZERO,shift))
    for j in range(1,len(ds)):
        (di,dm),ym,filled,real=ds[j];common=pm&pym&dm&ym
        for band in (1,2):
            valid=qm&common&(WINDOW[band]>.02)
            if valid.sum()<32:continue
            w,cs,opts=oneband(q,qm,di,dm,ym,common,band,(2,))
            if not np.any(w):continue
            refshift=action[-1] if action is not None and action[4]==band else ZERO
            ref=correlation(q,qm,pi,pm,refshift,band,common)
            opts0=[(0,0,ZERO,cs,filled)]
            if 2 in opts:
                _,delta,st,k=opts[2];opts0.append((2,k,delta,st,filled+push(real,ym,delta)-real))
            for kind,k,delta,cs,spec in opts0:
                y=anchor+gain*w*(spec-a)
                before=len(ys);item(y,w,j,band,kind,k,delta,cs,ref,common)
                if len(ys)>before:recipe.append((j,band,delta,refshift))
    return ys,ws,meta,features,recipe,best,ds
def perm_features(x,m,otherqual,ds,metadata,feat,recipes):
    q,qm=raman_ir(x,m);out=np.array(feat).copy();out[:,-4:]=otherqual
    if not ds:return out
    (pi,pm),ym,_,_=ds[0]
    for l,(j,b,shift,refshift) in enumerate(recipes[1:],1):
        (di,dm),ymj,_,_=ds[j];com=pm&ym&dm&ymj
        a=correlation(q,qm,di,dm,shift,b,com);r=correlation(q,qm,pi,pm,refshift,b,com)
        out[l,:2]=(a[:2]-r[:2])*min(a[2],r[2]);out[l,2:5]=a
    return out
