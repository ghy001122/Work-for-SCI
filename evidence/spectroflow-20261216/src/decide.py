"""All selection functions here use only predictions from nested validation."""
import os,json,time,sys,csv
from pathlib import Path
import numpy as np
from driver import S,conf,scope,names,data
def rank(counts,baseline,species,c,cost=0):
 species=np.asarray(species);c=np.asarray(c,int)
 sp,ii=np.unique(species,return_inverse=True);size=len(sp)
 def calc(counts):
  key=c*size+ii
  cnt=np.bincount(key,minlength=5*size).reshape(5,size)
  assert cnt.min()>0
  tp,fp,nt=[np.bincount(key,weights=w,minlength=5*size).reshape(5,size) for w in np.asarray(counts,float).T]
  den=tp+fp+nt
  f1=np.divide(2*tp,den,out=np.ones_like(den),where=den>0).mean(1)
  return f1,(fp/cnt).mean(1),fp[1:].sum()/cnt[1:].sum()
 f,fp,raw=calc(counts);w=calc(baseline)[0]
 over=sum(max(0,x/y-1) for x,y in zip([fp[0],fp[1:].mean(),raw],[1.171,.97,.875]))
 order=(float(over),-float(f[1:].mean()),-float(min(f[2]-w[2],f[4]-w[4])),-float(f[0]),float(cost))
 return dict(order=order,excess=over,clean=f[0],deg=f[1:].mean(),mask25=f[2],snr10=f[4],fp=fp[1:].mean(),raw=raw,clean_fp=fp[0])
def decide(prob,lock):
 p=np.asarray(prob,dtype=float);i=np.arange(len(p));parent=p.sum(-1)
 b=parent.argmax(1)
 log=lambda v:np.log(v.clip(1.e-32))
 b=np.where(log(parent[i,b])-log(parent[:,0])>=lock['parent_margin'],b,0)
 pool=p[i,b];j=pool[:,1:].argmax(1)+1
 a=np.where((pool[i,j]>0)&(log(pool[i,j])-log(pool[:,0])>=lock['family_margin']),j,0)
 return b*25+a
def agg(names_,m):
 out=[]
 for n in names_:
  with np.load(S/'labels'/n/f'a{m}.npz') as a:out.append({k:a[k] for k in 'tp fp truth species c controls'.split()})
 return {k:np.concatenate([d[k] for d in out]) for k in out[0]}
def readprob(f,q,tag):
 p=S/'models'/f'f{f}q{q}';probs=[];report=[]
 for seed in [2026,2027,2028]:
  stem=p/f'{tag}_{seed}'
  with np.load(stem.with_suffix('.npz')) as a:probs.append(a['prob'])
  report.append(json.loads(stem.with_suffix('.json').read_text()))
 return np.mean(probs,axis=0,dtype='d'),report
def select(f):
 import statistics
 out=S/'locks';out.mkdir(exist_ok=True);(S/'oof').mkdir(exist_ok=True)
 if (out/f'f{f}.json').exists():return
 cfg=json.loads((S/'protocol.json').read_text())['release']
 qs=sorted(set(range(4))-{f});keys=[names(f,q)[1] for q in qs]
 records=[];trials=[];picks={};sc=conf()
 for tag,g in sc.items():
  mv=int(g['move_cap_cm']);d=agg(keys,mv)
  allp=[readprob(f,q,tag) for q in qs];r=[v for _,t in allp for v in t];trials.extend(r)
  prob=np.concatenate([p for p,_ in allp]);cost=np.mean([v['elapsed_s'] for v in r])
  ep=[int(np.median([v['best_epoch'] for v in r if v['seed']==s])+.5) for s in [2026,2027,2028]]
  counts=np.stack([d['tp'],d['fp']],-1).reshape(len(prob),-1,2)
  w=np.column_stack([d['controls'][:,0],d['truth']])
  seen={}
  for pm in cfg['parent_margin']:
   for fm in cfg['family_margin']:
    lock=dict(fold=f,tag=tag,move=mv,epochs=ep,parent_margin=pm,family_margin=fm)
    act=decide(prob,lock)
    if act.tobytes() not in seen:
     selected=np.column_stack([counts[np.arange(len(act)),act],d['truth']])
     seen[act.tobytes()]=rank(selected,w,d['species'],d['c'],cost)
    z=dict(lock,**seen[act.tobytes()],edits=int((act%25>0).sum()),changes=int((act!=0).sum()))
    records.append(z)
    group='mlp' if tag=='MLP' else 'a'
    if group not in picks or z['order']<picks[group]['order']:picks[group]=z
 # Continuous non-neural baseline: tune mix on held-out inner spectra, once per fold.
 from common import read
 from supervise import reference
 refdata=[read(S/'inputs'/k/'shared.npz',['W','smooth','i']) for k in keys]
 idx=np.concatenate([z['i'] for z in refdata]);refs=reference(idx)
 smooth=[]
 for alpha in [0,.25,.5,.75,1.]:
  y=np.concatenate([((1-alpha)*z['W']+alpha*z['smooth']).astype('f') for z in refdata])
  cnt=np.column_stack([np.array([refs[i].evaluate(v)[:2] for i,v in zip(idx,y)]),d['truth']])
  smooth.append(dict(rank(cnt,w,d['species'],d['c']),alpha=alpha))
 for key,rows in [('selection',records),('trials',trials),('smooth',smooth)]:
  with (out/f'{key}{f}.csv').open('w',newline='') as fobj:
   wr=csv.DictWriter(fobj,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 a=picks['a'];a['mlp']=picks['mlp'];a['smooth']=min(smooth,key=lambda z:z['order'])['alpha']
 for q in qs:
  prob,_=readprob(f,q,a['tag'])
  np.savez_compressed(S/'oof'/f'a{f}_q{q}.npz',prob=prob,act=decide(prob,a))
 (out/f'f{f}.json').write_text(json.dumps(a,indent=2))
 print('LOCK',f,a,flush=True)
