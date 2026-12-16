"""Training/validation supervision only. One row per de-duplicated legal output.
Refinement labels use local miss-fit after protection in the observed segment.
"""
from common import *
from scipy.signal import peak_widths
def reference(ids):
 u=np.unique(ids)
 return {i:geo.Truth(y,m) for i,y,m in zip(u,rows('y',u),rows('ym',u))}
def shifts(tr,ref,b,old,oh,of,y,mu,w,ha,cap):
 # At least one supported reference within reach for an additional local match.
 # A reassignment may enlarge a hit set; use the new detected centre for access.
 ind=np.rint((mu-180)/2).astype(int)
 if not tr.mask[ind]:return -1,()
 if not len(ref) or min(abs(ref-mu))>24:return 0,()
 shifts=np.array([0,-2,2,-4,4,-6,6,-8,8],float)
 z=render.kernels(mu+shifts,w);z=(b+ha/z.max(1).clip(1.e-18)[:,None]*z).astype('f');z[0]=y
 wins=[]
 def consider(q,s,h,w2):
  det=set(peaks(q,.1)[0])
  if len(det)!=len(old)+1 or not old<det:return False
  cen=ax[next(iter(det-old))]
  if abs(cen-mu-s)>8:return False
  (_,fp,_),pairs,_=tr.evaluate(q,True);hit=set(dict(pairs))
  if not (fp<=of and oh<hit):return False
  err,t,u=min((abs(t-u),t,u) for t,u in pairs if t not in oh)
  window=tr.mask&(abs(ax-t)<=max(12,min(w*2,40)))
  err2=np.mean(abs(tr.y[window]-q[window]))
  wins.append((err,err2,abs(h-tr.y[(t-180)//2]),abs(s)+abs(w2/w-1)+abs(h/ha-1),t,u,s,h,w2))
  return True
 for s,q in zip(shifts,z):consider(q,s,ha,w)
 if not wins:return 0,()
 directs=any(row[6]==0 for row in wins)
 # Ampl./width refinement after coarse scan; all evaluations on complete float32 outputs.
 for s in sorted({row[6] for row in wins if row[0]==min(wins)[0]})[:2]:
  for amp,wd in [(min(cap,ha*1.18),w*.85),(max(.102,ha*.92),w*1.15),(ha,w*.80),(ha,w*1.20)]:
   if amp>cap:continue
   k=render.kernels(mu+s,wd)
   if k.max()>0:consider((b+amp/k.max()*k).astype('f'),s,amp,wd)
 wins.sort();a=wins[0]
 near=[v for v in wins if v[4]==a[4] and v[0]<=a[0]+2 and v[1]<=a[1]+.01]
 return int(not directs),near[:3]
