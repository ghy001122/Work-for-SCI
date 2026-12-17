"""Generate inner menu on excluded groups. Never applied to a final prediction."""
from delta_menu import *
from supervise import reference
import csv
def build(n):
 assert len(fitgrp(n)) in (2,3) and n in training_names()
 dst=C/'counts'/(n+'.npz')
 if dst.exists():return
 a=read(C/'obs'/(n+'.npz'));q=int(n.split('_')[1][1])
 assert np.all(META['fold'][a['i']]==q)
 refs=reference(a['i']);out=dict(i=a['i'],c=a['c'],sp=SP[a['i']],nref=np.array([sum(len(pk) for _,_,pk in refs[i].sections) for i in a['i']]))
 for r in (0,1,2,3):
  d=menu(n,r,a);key=str(r)+'_'
  ct=np.zeros((len(a['i']),5,3),int)
  for j,i in enumerate(a['i']):
   for k in np.flatnonzero(d['allowed'][j]):
    (tp,fp,err),hit,_=refs[i].evaluate(d['specs'][j,k],True)
    now=set(dict(hit))
    if k==0:old=now
    ct[j,k]=tp,fp,len(old-now)
  out.update({key+k:v for k,v in dict(tp=ct[:,:,0],fp=ct[:,:,1],lost=ct[:,:,2],valid=d['allowed'],value=d['value']).items()})
 save(dst,**out);print('inner',n,out['1_valid'].sum(0),flush=True)
def panel(f):
 t=fold(f);ns=train(t)
 d=cat([read(C/'counts'/(n+'.npz')) for n in ns])
 assert set(META['fold'][d['i']])==set(map(int,t))
 assert len(np.unique(d['sp']))==22*len(t)
 save(C/'dp'/f'f{f}.npz',**d)
def stats(d,m,pick):
 sp=d['sp'];c=d['c'];v=d['nref'];cell=5*np.unique(sp,return_inverse=True)[1]+c
 def pool(x):return np.bincount(cell,weights=x).reshape(-1,5)
 sel=(np.arange(len(sp)),pick);fp=m['fp'][sel];tp=m['tp'][sel]
 a=pool(tp);den=a+pool(fp+v);f1=np.divide(2*a,den,out=np.ones_like(a),where=den>0).mean(0)
 mf=(pool(fp)/pool(np.ones(len(sp)))).mean(0)
 g=np.array([mf[0],mf[1:].mean(),fp[c>0].mean()]);viol=np.maximum(0,g/[1.171,.960,550/640]-1)
 return dict(clean=f1[0],degraded=f1[1:].mean(),mask25=f1[2],snr10=f1[4],clean_fp=g[0],degraded_fp=g[1],fp=int(fp[c>0].sum()),tp=int(tp[c>0].sum()),violation=float(viol.sum()),utility=float(.3*f1[0]+.5*f1[1:].mean()+.1*(f1[2]+f1[4])),**{'slot'+str(x):int(sum(pick==x)) for x in range(5)})
def select():
 import datetime
 import affine
 assert not (L/'GENERATOR.json').exists()
 rows=[];decision=[]
 for f in range(5):
  d=read(C/'dp'/f'f{f}.npz')
  for r in range(4):
   m={k[2:]:v for k,v in d.items() if k.startswith(str(r)+'_')}
   m['allowed']=m['valid']
   dp=load(D/'calibration'/f'f{f}r{r}.json')
   for idx,param in enumerate(list(product([.20,.26,.32,.38,.46,.56,.70],[.08,.14,.20,.26,.32,.40],[.01,.08,.17]))+[dp['param']]):
    pick,_=hard(m,param)
    rows.append(dict(panel=f,recipe=r,ordinal=idx,mode='DP' if idx==126 else 'grid',add=param[0],drop=param[1],swap=param[2],**stats(d,m,pick)))
  best={}
  for k in ['Rule','Delta']:
   cand=[a for a in rows if a['panel']==f and ((a['recipe']==0)==(k=='Rule'))]
   chosen=min(cand,key=lambda u:(u['violation']>0,u['violation'],-u['utility'],-u['tp'],u['recipe'],u['ordinal']))
   best[k]=chosen
   print(f,k,chosen,flush=True)
  r=best['Delta']['recipe']
  m={k[2:]:v for k,v in d.items() if k.startswith(str(r)+'_')}
  dp=load(D/'calibration'/f'f{f}r{r}.json')
  logits=affine.run(dp['arms'],m['value'],m['valid'])
  controls=[]
  for idx,(u,v,z) in enumerate(affine.offsets()):
   pick=affine.decide(logits,m['valid'],idx)
   controls.append(dict(panel=f,recipe=r,ordinal=idx,mode='SimpleArbiter',add=v,drop=u,swap=z,**stats(d,m,pick)))
  best['Simple']=min(controls,key=lambda u:(u['violation']>0,u['violation'],-u['utility'],-u['tp'],u['ordinal']))
  rows.extend(controls)
  decision.append(best)
 with (D/'tables/inner_search.csv').open('w',newline='',encoding='utf8') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 write(L/'GENERATOR.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seeds=SEEDS,choices=decision,method='delta v1, hard budgets then registered composite',strict_UQ=[1,.32,.2,.08]))
if __name__=='__main__':
 if sys.argv[1]=='select':select()
 else:
  ns=[n for n in training_names() if len(fitgrp(n)) in (2,3)]
  local_process(build,ns,4)
  for f in range(5):panel(f)
