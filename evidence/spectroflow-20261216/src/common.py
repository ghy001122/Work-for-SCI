"""Shared geometry and path adapters. Only load scoped rows of Raman."""
import os, sys, time, json, zipfile
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np
S=Path(__file__).resolve().parents[1]
SRC=S.parent/'rpa-former-20261212/cache/inputs2026.npz'
sys.path.insert(0,str(S/'src/frozen'))
import frozen_geometry as geo, render, build_pool as bp
from frozen_geometry import RAMAN as ax,segment_indices as peaks
from physical_route import _line,_width
def read(p,fields=None):
 with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in fields or a.files}
def rows(k,ids):
 with zipfile.ZipFile(SRC) as z,z.open(k+'.npy') as f:
  v=np.lib.format.read_magic(f); shape,order,ty=np.lib.format.read_array_header_1_0(f)
  assert v==(1,0) and not order and shape[1]==625
  out=np.empty((len(ids),625),ty); start=f.tell();size=625*ty.itemsize
  for j in np.argsort(ids):
   f.seek(start+int(ids[j])*size)
   out[j]=np.frombuffer(f.read(size),ty)
  return out
META=read(SRC,['ids','species','fold','gallery_query'])
SP=np.unique(META['species'],return_inverse=True)[1]
ROLES='Q1 Q2 R P R2 G7 D R1'.split()
H=8;K=24
def key(t,q):return 't'+''.join(map(str,sorted(t)))+'_q'+str(q)
def pick(y,h,a,b,mu,w,height):
 if not a:return y[h]
 k=render.kernels(mu[h,a-1],w[a-1]);return (y[h]+(height[h,a-1]/k.max())*k).astype('f')
def spectrum(d,j,index):
 h,a=divmod(int(index),25)
 return pick(d['bases'][j],h,a,None,d['nu'][j],d['width'][j],d['height'][j])
def getbank(fit):
 fit=np.asarray(fit,int);y=rows('y',fit);m=rows('ym',fit)
 y[~m]=0
 occ,cap=bp._ledger(y,m)
 return y,m,occ,cap
def second_line(y,ys,idx):
 cur=y.astype(float).copy();a,b=[ys[k] for k in range(3) if k!=idx]
 ix,ah=peaks(a.astype(float),.10);iy,bh=peaks(b.astype(float),.10)
 pairs=sorted((-min(ah['prominences'][i],bh['prominences'][j]),ax[ix[i]],ax[iy[j]]) for i,j in zip(*np.where(abs(ix[:,None]-iy[None,:])<=4)))
 old=ax[peaks(cur,.10)[0]]
 for _,x,t in pairs:
  if np.any(abs(x-old)<=8) or np.any(abs(t-old)<=8):continue
  nu=(x+t)/2;w=(_width(a,x)+_width(b,t))/2
  nxt=cur+.12*_line(nu,w);new=ax[peaks(nxt,.1)[0]]
  if len(new)==len(old)+1 and np.isin(old,new).all() and abs(np.setdiff1d(new,old)[0]-nu)<=8:return nxt.astype('f')
 return y.astype('f')
def quality(x,m):
 v=m[:-2]&m[1:-1]&m[2:]
 return m.mean(),np.median(abs(np.diff(x,2)[v])) if v.any() else 1.
