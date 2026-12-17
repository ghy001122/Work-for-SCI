"""Train only. F always fits a subset disjoint from each H training query."""
from omega_menu import *
from supervise import reference
from common import rows,META,SP
def gallery(q):
 g=np.flatnonzero((META['fold']==q)&~META['gallery_query']);g=g[np.argsort(SP[g],kind='stable')]
 m=rows('ym',g).all(0);z=rows('y',g)[:,m].astype('d');lib=z/np.linalg.norm(z,axis=1)[:,None]
 def fn(i,y):
  x=y[:,m].astype(float);u=x@lib.T/np.maximum(1e-10,np.linalg.norm(x,axis=1,keepdims=True))
  good=SP[i]==SP[g]
  if not META['gallery_query'][i] or not good.any():return np.zeros(len(x))
  assert i not in g
  v=u[:,good].max(1)-u[:,~good].max(1)
  return (v-v[0]).clip(-1,1)
 return fn
def counts(z,ref,fn):
 n=len(z['i']);a=np.zeros((n,5,3),int);nr=[];ret=np.zeros((n,5),'f')
 for j,(i,c) in enumerate(zip(z['i'],z['c'])):
  tr=ref[i];nr.append(sum(len(r) for l,h,r in tr.sections))
  if c==0:ret[j]=fn(i,z['spec'][j])
  for k in np.flatnonzero(z['valid'][j]):
   (tp,fp,_),pairs,_=tr.evaluate(z['spec'][j,k],True)
   now=set(dict(pairs))
   if k==0:old=now
   a[j,k]=tp,fp,len(old-now)
 return dict(nref=np.array(nr),tp=a[:,:,0],fp=a[:,:,1],lost=a[:,:,2],gallery=ret,sp=SP[z['i']])
def make(name):
 assert name in training_names() and 'half' not in name
 path=cache('H',name)
 if path.exists():return
 start=time.perf_counter();t=fitgrp(name);b=ingredients(name);d=b[0];ref=reference(d['i']);q=int(name.split('_')[1][1]);fn=gallery(q)
 assert np.all(META['fold'][d['i']]==q) and str(q) not in t
 h={};aux={};num={}
 for r in (1,2,3,0):
  z,shared=proposal(name,b,r)
  for mode in (['main','quality'] if r==1 else ['main']):
   if mode=='quality':z,_=proposal(name,b,r,mode=mode,shared=shared)
   key='q' if mode=='quality' else str(r)
   for k in ['context','alt','add','valid','is_t1','i','c']:h[key+'_'+k]=z[k]
   for k,v in counts(z,ref,fn).items():h[key+'_'+k]=v
   for k in ['spec','family','tsource','kind','center','detected','k_risk','t1_count','t0_count','family_logit','template_valid','shift']:aux[key+'_'+k]=z[k]
   num[key]=int(z['is_t1'].sum())
 save(cache('Hmenus',name),**aux)
 save(path,**h)
 print(name,len(d['i']),num,round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
 tasks=[n for n in training_names() if 'half' not in n] if sys.argv[1]=='all' else sys.argv[1:]
 local_process(make,tasks,5)

