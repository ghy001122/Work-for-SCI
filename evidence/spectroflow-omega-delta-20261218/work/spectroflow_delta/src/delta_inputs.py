"""Target-free candidate construction. Only fitted-library Raman may enter."""
from pathlib import Path
import sys,os,json,time
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
D=Path(__file__).resolve().parents[1]
O=D.parent/'spectroflow_omega'
sys.path.insert(0,str(O/'src'))
from om import read,write,save,load,role,fitgrp,fold,scopes,train,cat,paths,SEEDS,local_process,meta,training_names
from omega_upstream import release_names,check
from bank.bank_features import adapt_bank,scope_mask
from omega_kit import physics as ph
from common import SP,getbank,META,SRC
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.signal import peak_prominences,peak_widths,find_peaks
from scipy.special import expit
AX=ph.AXIS
C=D/'cache';P=D/'predictions';L=D/'locks';W=D/'fits'
N=48
def files(n):
 return paths(n) if n!='new' else {k:D/'independent'/(k+'.npz') for k in ('upstream','a0','shared')}
def data(n):
 p=files(n)
 a=read(p['shared'],'i c smooth bases x m panel context width W amp')
 a.update(read(p['a0'],'nu valid family'))
 a.update(read(p['upstream'],'fit input_member_ok input_members donor'))
 fit=a['fit']
 assert np.isin(a['donor'][a['donor']>=0],fit).all()
 if n!='new':check(n)
 legal=scope_mask(SP[fit],88,excluded=[] if len(fit)==160 else SP[a['i']])
 a['fam']=adapt_bank(a,legal)['family'][:,0]
 return a
def sm(x,m,s):
 return gaussian_filter1d(x*m,s,axis=-1)/gaussian_filter1d(m.astype('f'),s,axis=-1).clip(.001)
def sim(x,m,b,bm):
 # pairwise centered cosine on common visible bands, raw and two band-pass scales
 mm=m.astype('f');bm=bm.astype('f');den=(mm@bm.T).clip(1)
 def corr(a,d):
  a=a*mm;d=d*bm;sa=a@bm.T;sd=mm@d.T
  cov=a@d.T-sa*sd/den
  va=a**2@bm.T-sa**2/den;vd=mm@(d**2).T-sd**2/den
  return (cov/np.sqrt((va*vd).clip(1e-7))).clip(-1,1)
 u=sm(x,m,4);v=sm(b,bm,4)
 return np.stack([corr(u,v),corr(u-sm(x,m,32),v-sm(b,bm,32)),corr(sm(x,m,1)-sm(x,m,9),sm(b,bm,1)-sm(b,bm,9))],-1)
def make(n):
 p=C/'obs'/(n+'.npz')
 if p.exists():return
 start=time.perf_counter()
 d=data(n);fit=d['fit']
 y,mask,_,cap=getbank(fit);iy=read(SRC,'ir im')
 sim3=sim(d['x'],d['m'],iy['ir'][fit],iy['im'][fit])
 from frozen_geometry import segment_indices,spans
 ledger=np.zeros_like(y)
 widths=np.zeros_like(y)
 for z in range(len(fit)):
  for l,r in spans(mask[z]):
   pk=segment_indices(y[z,l:r].astype(float),.10)[0]+l
   if len(pk):
    ledger[z,pk]=y[z,pk]
    widths[z,pk]=2*peak_widths(y[z],pk)[0]
 sg,inv=np.unique(SP[fit],return_inverse=True)
 inc=maximum_filter1d(ledger,9,axis=1)
 pres=np.stack([(inc[inv==g]>0).any(0) for g in range(len(sg))])
 obs=np.stack([mask[inv==g].any(0) for g in range(len(sg))])
 rates=(pres.sum(0)+.5)/(obs.sum(0)+1)
 rows=[]
 for j,s in enumerate(d['smooth']):
  x,m=d['x'][j],d['m'][j]
  simj=sim3[j];z=simj@np.array([.32,.53,.15])
  rank=np.argsort(-z,kind='stable');_,g=np.unique(inv[rank],return_index=True)
  rank=rank[np.sort(g)]
  idx=rank[:12];scores=z[idx];post=np.exp(16*(scores-scores[0]));post/=post.sum()
  weighted=post@inc[idx];ranked=post@(inc[idx]>0)
  occ=post@ledger[idx];density=gaussian_filter1d(occ,1.55)
  peak=ph.peak_indices(s);bs=d['bases'][j,[6,7,4,5]]
  old=set(peak);nu=d['nu'][j,0];valid=d['valid'][j,0]
  # anchored lines, donor families, then unwarped peaks supported by a smoothed IR neighbour
  entries=[(int(k),0,0,0,-1) for k in peak]
  high=find_peaks(density)[0];high=high[np.argsort(-density[high])]
  extras=[(AX[k],np.clip(np.max(widths[idx,max(k-2,0):k+3],initial=0),6,24),-1) for k in high[:30]]
  candidates=[(nu[k],d['width'][j,k],k) for k in np.flatnonzero(valid)]+extras
  for center,width,family in candidates:
   if len(entries)>=N:break
   if not 182<=center<=1426 or not width>0:continue
   if any(abs(center-AX[v[0]])<9 for v in entries):continue
   for ht in [.12,.18]:
    test=ph._single(s,old,center,width,ht,float(d['amp']))
    if test is not None:break
   if test is None:continue
   pos=int((test[1]-180)/2)
   if any(abs(pos-v[0])<5 for v in entries):continue
   entries.append((pos,center,width,ht,family))
  assert 0<len(entries)<=N
  k,mu,w,h,fam=np.array(entries).T;k=k.astype(int);fam=fam.astype(int);num=len(k)
  keep=h==0;mu[keep]=AX[k[keep]];pr=np.zeros(num)
  if len(peak):pr[keep]=peak_prominences(s,peak)[0];w[keep]=2*peak_widths(s,peak)[0]
  near=(k[:,None]+np.arange(-4,5)).clip(0,624)
  pmax=bs[:,near].max(-1).T;arg=bs[:,near].argmax(-1).T-4
  yy=inc[idx][:,k].T;delta=ledger[idx][:,near].argmax(-1).T-4
  votes=(yy>0);weight=yy*post;mass=weight.sum(1)
  dx=(weight*delta).sum(1)/mass.clip(1e-6)
  common=pres[:,k].astype('f');seen=obs[:,k].astype('f')
  hits=common.T@common;miss=seen-common
  support=seen.T@seen
  graph=np.log((hits+.5)*(miss.T@miss+.5)/((common.T@miss+.5)*(miss.T@common+.5)))
  graph*=support/(support+10)*(abs(k[:,None]-k[None,:])>8)
  ctx=d['context'][j];ix=np.rint((mu-374)/2).astype(int)[:,None]+np.arange(-8,9)
  loc=ix.clip(0,len(x)-1);good=((ix==loc)&m[loc]).all(1)
  lx=x[loc]*good[:,None]
  fine=sm(x,m,1.7);coarse=sm(x,m,12);smoothdiff=(fine-coarse)[loc]*good[:,None]
  dd=(m[2:]&m[:-2]&m[1:-1]);noise=np.median(abs(np.diff(x,2))[dd]) if dd.any() else 1.
  famv=d['fam'][j,fam.clip(0)]*(fam>=0)[:,None]
  memb=d['input_members'][j,fam.clip(0)]
  memok=d['input_member_ok'][j,fam.clip(0)]&(fam>=0)[:,None]
  mwt=memok/(memok.sum(1)[:,None].clip(1))
  mcent=(memb[:,:,0]-mu[:,None]);mov=(mcent*mwt).sum(1)
  smem=(memb[:,:,3]*mwt).sum(1)
  rough=np.mean(abs(s[near][:,1:]-s[near][:,:-1]),1)
  qual=np.r_[ctx,m.mean(),noise,scores[:3],scores[0]-scores[1],len(peak),s.max()]
  ff=np.column_stack([keep,pr,mu/1000,w,s[k],s[near].max(1),rough,pmax,arg,bs[:,k].T,
    rates[k],pres[:,k].sum(0)/len(sg),ranked[k],weighted[k],yy[:,:3],votes.sum(1),dx,(weight*abs(delta-dx[:,None])).sum(1)/mass.clip(1e-5),
    density[k],(fam>=0),mov,smem,np.sqrt((mwt*mcent**2).sum(1)),famv[:,1:9],famv[:,12:16],good,lx[:,8],lx.max(1),smoothdiff.max(1),smoothdiff.min(1),
    np.broadcast_to(qual,(num,len(qual)))])
  # Fixed physical comparator as a prior, identical admissibility for neural and rule.
  cons=pmax[:,:3].clip(max=.18).mean(1)
  simple=.42*weighted[k]+.23*ranked[k]+.16*rates[k]+.75*cons+.15*pr+.04*keep
  def pad(z):return np.pad(z,[(0,N-num)]+[(0,0)]*(z.ndim-1)).astype('f')
  rows.append(dict(features=pad(ff),edge=np.pad(graph,((0,N-num),(0,N-num))).astype('f'),local=pad(np.stack([lx,smoothdiff],1)),
      valid=np.arange(N)<num,keep=pad(keep).astype(bool),grid=pad(k).astype('i'),mu=pad(mu),width=pad(w),height=pad(h),simple=pad(simple),
      quality=np.array([m.mean(),noise,scores[0]],'f')))
 out={k:np.stack([r[k] for r in rows]) for k in rows[0]}
 out.update(i=d['i'],c=d['c'],S=d['smooth'],cap=d['amp'])
 assert all(np.isfinite(arr).all() for arr in out.values())
 save(p,**out)
 print(n,len(rows),out['features'].shape,out['valid'].sum(),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
 names=sys.argv[1:]
 if names==['train']:names=[n for n in training_names() if 'half' not in n]
 if names==['predict']:names=release_names()+['new']
 local_process(make,names,5)
