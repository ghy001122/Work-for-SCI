"""Masked pairwise IR statistics. No Raman labels or fitted quantities enter this cache."""
import sys
import numpy as np
from scipy.signal import savgol_filter
from base import C,corpus,write,read,spans
def rough(x,m):
    good=m[2:]&m[1:-1]&m[:-2]
    if good.sum()<8:return 0.
    val=np.diff(x.astype(float),n=2)[good];span=np.ptp(np.percentile(x[m],[2,98]))
    return float(np.median(abs(val-np.median(val)))/(.6745*np.sqrt(6)*max(span,1e-8)))
def scaled(x,kind):
    if kind==0:return x,np.ones(len(x),bool)
    if kind==1:a,b=x.min(1),x.max(1)
    else:a,b=np.percentile(x,[2,98],axis=1)
    dif=b-a;return np.clip((x-a[:,None])/np.maximum(dif[:,None],1e-10),0,1),dif>1e-8
def pairset(q,qm,dx,dm,version):
    # Columns are RMS, derivative dissimilarity, two log ratios, support, fallback flag.
    out=np.zeros((len(q),len(dx),6),float);out[:,:,0]=np.inf
    uq,qi=np.unique(qm,axis=0,return_inverse=True);ud,di=np.unique(dm,axis=0,return_inverse=True)
    for j,m in enumerate(uq):
        ix=np.flatnonzero(qi==j)
        for k,n in enumerate(ud):
            iy=np.flatnonzero(di==k);common=m&n;u=np.flatnonzero(common)
            if len(u)<(32 if version else 1):continue
            a,va=scaled(q[ix][:,u].astype(float),version);b,vb=scaled(dx[iy][:,u].astype(float),version)
            aa=(a*a).mean(1);bb=(b*b).mean(1)
            rms=np.sqrt(np.maximum(0,aa[:,None]+bb[None,:]-2*(a@b.T)/len(u)))
            lr=np.log((np.sqrt(aa)[:,None]+1e-5)/(np.sqrt(bb)[None,:]+1e-5))
            if version==2:
                a=a.copy();b=b.copy()
                for sl in np.split(np.arange(len(u)),np.flatnonzero(np.diff(u)!=1)+1):
                    if len(sl)>=5:
                        a[:,sl]=savgol_filter(a[:,sl],5,2,axis=1)
                        b[:,sl]=savgol_filter(b[:,sl],5,2,axis=1)
            edge=np.diff(u)==1;nr=edge.sum();ld=np.zeros_like(rms);dc=np.zeros_like(rms)
            if nr:
                ap=np.diff(a,axis=1)[:,edge];bp=np.diff(b,axis=1)[:,edge]
                sa=np.sqrt((ap*ap).mean(1));sb=np.sqrt((bp*bp).mean(1))
                ld=np.log((sa[:,None]+1e-5)/(sb[None,:]+1e-5))
                dc=(1-np.clip((ap@bp.T)/np.maximum(nr*sa[:,None]*sb[None,:],1e-12),-1,1))*.5
            out[np.ix_(ix,iy)]=np.stack(np.broadcast_arrays(np.where(va[:,None]&vb[None,:],rms,np.inf),dc,lr,ld,len(u)/max(m.sum(),1),float(nr<8)),-1)
    return out
def build():
    d=corpus();dx=d["ir"];dm=d["im"]
    unique,maskid=np.unique(d["mask"].reshape(-1,1814),axis=0,return_inverse=True)
    rr=np.array([[[rough(x,m) for x,m in zip(xs,ms)] for xs,ms in zip(z,d["mask"])] for z in d["x"]])
    write(C/"quality.npz",rough=rr,maskid=maskid.reshape(5,160),unique=unique,donorrough=np.array([rough(x,m) for x,m in zip(dx,dm)]))
    for v in (0,1,2):
        path=C/f"geom{v}.npy"
        if not path.is_file():
            ar=np.lib.format.open_memmap(str(path)+".part",mode="w+",dtype="float64",shape=(4,5,160,160,6))
            for s in range(4):
                for c in range(5):
                    if s and c<3:ar[s,c]=ar[0,c]
                    else:ar[s,c]=pairset(d["x"][s,c],d["mask"][c],dx,dm,v)
            ar.flush();del ar
            import os
            os.replace(str(path)+".part",path)
        path=C/f"witness{v}.npy"
        if not path.is_file():
            ar=np.lib.format.open_memmap(str(path)+".part",mode="w+",dtype="float32",shape=(len(unique),160,160,6))
            for k,m in enumerate(unique): ar[k]=pairset(dx,dm&m,dx,dm,v)
            ar.flush();del ar
            import os
            os.replace(str(path)+".part",path)
        print("geometry",v,"complete",flush=True)
if __name__=="__main__":build()
