from pathlib import Path
import sys,json,os,time
import numpy as np
R=Path(__file__).resolve().parents[1];C=R/'cache';K=R/'configs';old=R.parent/'physroute-former-20261213'
sys.path.append(str(old/'src'))
import experts as ex
from base import corpus,scopes,read,write,js,stat,top,mixed,JW
import actions,oracle,features

def load(f,role):
 key=role+str(f);z=read(C/(key+'.npz')); d=corpus();s=d['species']; cfg=ex.cfg(ex.OLD/'configs'/f'front{f}.json'); rows=[]
 for name in features.SCOPES[role]:
  sc=scopes()[f'{f}/{name}']; fit,q=sc['fit'],sc['query'];ix=np.isin(z['i'],q)
  assert not set(s[fit])&set(s[q]) and len(set(s[q]))==22
  assert all(sorted(z['i'][ix&(z['c']==c)])==sorted(q) for c in range(5))
  assert np.isin(z['donor'][ix][z['legal'][ix].astype(bool)],fit).all()
  rows.append(dict(scope=name,stream=int(role=='val'),library=sc['library'],fit=fit,query=q,ids=d['ids'][q],species=s[q],views=ix.sum()))
 assert sum(r['views'] for r in rows)==len(z['i'])
 assert np.allclose(z['gain'],cfg['gain']) and np.allclose(z['cut'],cfg['align_cut'])
 js(K/(key+'_roles.json'),dict(fold=f,role=role,gain=cfg['gain'],cut=cfg['align_cut'],roles=rows))
 met=z.pop('met');z.pop('comp',None)
 def cached(k,fn):
  path=C/(key+k+'.npz')
  if path.exists():return read(path)
  obj=fn();write(path,**obj);return obj
 a=cached('_actions',lambda:actions.generate(z));m=cached('_counts',lambda:oracle.score(z,a));ok=z['legal'].astype(bool)
 np.testing.assert_allclose(m['G_met'][:,[0,1,4]][ok],met[ok],atol=1e-7)
 print(key,len(z['i']), 'zero validated',flush=True)
 return z,a,m
if __name__=='__main__':
 js(K/'boundary.json',actions.selftest())
 for fold in map(int,sys.argv[1:]):
  for role in ('val','train'):load(fold,role)
