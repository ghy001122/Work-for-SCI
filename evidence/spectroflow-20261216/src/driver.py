from pathlib import Path
import sys,os,csv,json, time
import numpy as np
S=Path(__file__).resolve().parents[1]
def scope(t,q):return 't'+''.join(map(str,sorted(t)))+'_q'+str(q)
def conf():
 with (S/'input/stage_a.csv').open(encoding='utf-8-sig') as f:out={r['id']:r for r in csv.DictReader(f)}
 out['MLP']=dict(out['C'],id='MLP')
 return out
def names(f,q):
 t=set(range(4))-{f,q}
 return [scope(t-{k},k) for k in sorted(t)],scope(t,q)+('_oof' if f==4 else '')
def data(names,move,labels=True,extra=False):
 rows=[];offset=0
 for name in names:
  p=S/'inputs'/name;d={}
  for fn,keys in [(p/'shared.npz','x m context panel heights i'+(' bases width' if extra else '')),(p/f'a{move}.npz','base family nu valid anchor measured cap legal'+(' height detected' if extra else ''))]:
   with np.load(fn) as a:d.update({k:a[k] for k in keys.split()})
  if labels:
   with np.load(S/'labels'/name/f'a{move}.npz') as a:
    d.update({k:a[k] for k in 'tp fp truth species repair c'.split()})
    if extra:
     sol=a['solutions'];sol[:,0]+=offset;d['solutions']=sol
  offset+=len(d['i']);rows.append(d)
 return {k:np.concatenate([d[k] for d in rows]) for k in rows[0]}
