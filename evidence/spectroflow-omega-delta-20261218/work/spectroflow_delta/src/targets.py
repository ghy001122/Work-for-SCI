"""Create scoped labels for network cross-fitting. Never open external outcomes."""
from delta_inputs import *
from supervise import reference
def label(n):
 assert n in training_names() and 'half' not in n
 dst=C/'train'/(n+'.npz')
 if dst.exists():return
 z=read(C/'obs'/(n+'.npz'))
 q=int(n.split('_')[1][1]);assert (META['fold'][z['i']]==q).all() and str(q) not in fitgrp(n)
 tr=reference(z['i'])
 y=np.zeros_like(z['mu']);known=y.copy();dx=y.copy();has=y.copy();reach=y.copy()
 for j,(i,k,a,v,b) in enumerate(zip(z['i'],z['grid'],z['mu'],z['valid'],z['keep'])):
  r=tr[i]
  (_,_,_),pairs,_=r.evaluate(z['S'][j],True)
  old=dict(pairs);hit=set(old.values())
  remain=np.asarray([AX[t] for l,u,idx in r.sections for t in idx if AX[t] not in old])
  seen=r.mask[(k[:,None]+np.arange(-4,5)).clip(0,624)].all(1)
  known[j]=seen&v
  y[j,b]=np.isin(AX[k[b]],list(hit))
  if len(remain):
   disp=remain[None,:]-a[:,None];ind=abs(disp).argmin(1)
   diff=disp[np.arange(N),ind]
   y[j,~b]=(abs(AX[k[~b],None]-remain[None,:])<=8).any(1)
   has[j]=~b&v&seen&(abs(diff)<=8)&((abs(disp)<=8).sum(1)==1)
   dx[j]=np.where(has[j],diff,0.)
   reach[j]=~b&v&seen&(abs(diff)<=14)
  y[j]*=known[j]
 for key in ('S','cap','width','mu','height','grid','quality','simple'):z.pop(key)
 save(dst,**z,sp=SP[z['i']],target=y,known=known,dx=dx,has=has,reach=reach)
 print(n,'positives',int(y.sum()),'known',int(known.sum()),'shift',int(has.sum()),flush=True)
if __name__=='__main__':local_process(label,[n for n in training_names() if 'half' not in n],4)
