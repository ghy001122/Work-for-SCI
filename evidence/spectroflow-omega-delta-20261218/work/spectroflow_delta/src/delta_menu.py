"""Prediction-only edits. No training labels imported."""
# Public replay starts after candidate extraction. See delta_inputs.py for the original builder.
from pathlib import Path
import sys, json
import numpy as np
from scipy.special import expit
from scipy.signal import peak_prominences
D=Path(__file__).resolve().parents[1]
sys.path.append(str(D.parent/'spectroflow_omega/src'))
from omega_kit import physics as ph
AX=ph.AXIS
C=D/'cache'
L=D/'locks'
def fitgrp(name):return name.split('_')[0][1:]
def read(p,fields=None):
 with np.load(p,allow_pickle=False) as a:
  return {k:a[k] for k in (fields.split() if isinstance(fields,str) else fields or a.files)}
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
from peaknet import forward
from itertools import product
def scores(n,a,r):
 if r==0:
  return np.clip(a['simple'],.001,.999),np.zeros_like(a['mu'])
 t='0123' if n=='new' else fitgrp(n)
 raw=forward(t,a,r)
 mean=expit(raw[:,:,:,:2]).mean(0)
 p=mean[:,:,0];q=mean[:,:,1]
 post=np.where(a['keep'],p,.88*p+.12*q)
 alpha=[0,.75,.55,.85][r]
 p=alpha*post+(1-alpha)*a['simple']
 # Displacement is small unless the three seeds agree.
 dx=raw[:,:,:,2];move=dx.mean(0)/(1+dx.std(0)/3)
 return p.clip(.001,.999),move.clip(-8,8)
def suppress(s,old,k):
 # Clip the connected prominence lobe to just below detection, leave other peaks invariant.
 pr,l,r=peak_prominences(s,[k])
 if pr[0]>=.25:return
 level=s[k]-pr[0]+.086
 lo=hi=k
 while lo>l[0] and s[lo-1]>=level:lo-=1
 while hi<r[0] and s[hi+1]>=level:hi+=1
 z=s.copy();z[lo:hi+1]=np.minimum(z[lo:hi+1],level)
 if set(ph.peak_indices(z))==old-{k}:return z
def price(d,ap,dp,swap):
 p1,p2,delp,occ=d['value'].T
 # A risk premium is determined by the apparent occupancy, never by condition metadata.
 charge=ap+.045*(occ>=2)+.025*(occ>=3)-.026*(occ==0)
 return np.stack([p1*0,dp-delp,p1-charge,p1-delp-swap,p1+p2-2*charge-.04],-1)
def hard(d,param):
 score=price(d,*param)
 score=np.where(d['allowed'],score,-1.e3);ix=score.argmax(1)
 return ix,score
def menu(n,r,a=None):
 if a is None:a=read(C/'obs'/(n+'.npz'))
 pp,move=scores(n,a,r);num=len(pp)
 specs=np.repeat(a['S'][:,None,:],5,1);paired=specs.copy()
 allowed=np.zeros((num,5),bool);allowed[:,0]=True
 val=np.zeros((num,4),'f');cent=np.full((num,2),np.nan)
 ids=np.full((num,3),-1,int);det=np.zeros((num,2))
 for j,s in enumerate(a['S']):
  old=set(ph.peak_indices(s));keep=a['keep'][j];valid=a['valid'][j]
  add=np.where(valid&~keep)[0];prior=np.where(keep)[0]
  ranked=add[np.argsort(-pp[j,add],kind='stable')]
  first=[];base=s;rm=None;delp=1.
  for f in prior[np.argsort(pp[j,prior],kind='stable')]:
   k=a['grid'][j,f]
   temp=suppress(s,old,k)
   if temp is not None:
    base=temp;delp=pp[j,f];rm=k;ids[j,2]=f
    if len(old)>1:
     allowed[j,1]=True;specs[j,1]=paired[j,1]=base
    break
  for f in ranked:
   m0=float(a['mu'][j,f]);width=float(a['width'][j,f]);height=float(a['height'][j,f])
   m1=float(np.clip(m0+move[j,f],180,1428))
   if first and abs(m1-first[0][2])<=16:continue
   def render(z,k,m):return ph._single(z,k,m,width,height,float(a['cap']))
   ref=render(s,old,m0)
   if ref is None:continue
   shifted=render(s,old,m1)
   if shifted is None:shifted=ref;m1=m0
   if not first:
    allowed[j,2]=True;specs[j,2]=shifted[0];paired[j,2]=ref[0];ids[j,0]=f
    cent[j]=m0,m1;det[j]=ref[1],shifted[1]
    first.append((f,m0,m1))
    if rm is not None and abs(AX[rm]-m1)>10 and abs(AX[rm]-m0)>10:
     b=render(base,old-{rm},m1);b0=render(base,old-{rm},m0)
     if b is not None and b0 is not None:
      allowed[j,3]=True;specs[j,3]=b[0];paired[j,3]=b0[0]
   else:
    b=render(specs[j,2],set(ph.peak_indices(specs[j,2])),m1)
    b0=render(paired[j,2],set(ph.peak_indices(paired[j,2])),m0)
    if b is not None and b0 is not None:
     allowed[j,4]=True;specs[j,4]=b[0];paired[j,4]=b0[0];ids[j,1]=f
     break
  val[j]=[pp[j,k] if k!=-1 else 0. for k in ids[j,:2]]+[delp,len(old)]
 assert np.isfinite(specs).all() and specs.min()>=0
 return dict(specs=specs,paired=paired,allowed=allowed,cent=cent,value=val,ids=ids,det=det,score=pp)
def publish(n,r,param,rs=None,aff=None):
 a=read(C/'obs'/(n+'.npz'))
 d=menu(n,r,a);ix,logit=hard(d,param);j=np.arange(len(ix))
 y=d['specs'][j,ix];other=d['paired'][j,ix]
 out=dict(i=a['i'],c=a['c'],axis=AX,y=y,no_shift=other,action=ix,
  k_risk=1.-d['value'][:,0],logits=logit,name=np.array(n),
  mu0=d['cent'][:,0],mu1=d['cent'][:,1],valid0=d['allowed'][:,2],valid1=d['allowed'][:,2],
  fixed0=d['paired'][:,2],fixed1=d['specs'][:,2],applied_shift=(y!=other).any(1),
  cand_mu=a['mu'],cand_valid=a['valid']&~a['keep'],score=d['score'],simple_score=a['simple'],candidate_indices=d['ids'],allowed=d['allowed'])
 if rs is not None:
  rule=menu(n,0,a);ii,_=hard(rule,rs)
  import affine
  logits=affine.run(aff[0],d['value'],d['allowed'])
  sa=affine.decide(logits,d['allowed'],aff[1])
  out.update(Rule=rule['specs'][j,ii],rule_action=ii,Simple=d['specs'][j,sa],simple_action=sa)
 return out
