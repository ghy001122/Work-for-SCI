"""PSG role adapter. No scores or training labels in the returned fields."""
from pathlib import Path
import sys,os,re,json
import numpy as np
R=Path(__file__).resolve().parents[1];C=R/'cache';K=R/'configs';T=R/'tables'
O=R.parent/'physroute-former-20261213';D=R.parent/'physroute-dapom-20261214'
sys.path.insert(0,str(O/'src'))
import experts,base
FIELDS="i c x glob bg gain cut ys sig fill support donor legal op dist amp raw terms band shift mass slope effective".split()
def load(key):
 role,f,p,h=re.fullmatch(r'(train|val|refit|pubcal|pub)([0-3])(?:_([01]))?(?:_([01]))?',key).groups()
 f=int(f);outer=role.startswith('pub');st=dict(train=0,refit=0,val=1,pubcal=2,pub=3)[role]
 fn=(O if outer else D)/'cache'/(key+'.npz')
 extra={'pub':['neural'],'pubcal':['r','neural_s']}.get(role,[])
 with np.load(fn,allow_pickle=False) as a:z={k:a[k] for k in FIELDS+extra}
 i,c=z['i'],z['c'];N=len(i);rr=np.arange(N);ss=np.full(N,'',dtype='U12')
 with np.load(base.C/'inputs2026.npz',allow_pickle=False) as d:
  spec=d['species'];half=d['half'][i];ids=d['ids'][i]
  if outer:
   dest=half if role=='pub' else int(h)
   assert np.allclose(z['gain'],d['gain'][f,int(p),dest]) and np.allclose(z['cut'],d['cuts'][f,int(p),dest,0])
 nms=dict(train=['nested1','nested2'],val=['inner0'],refit=['inner0','inner1','inner2']).get(role,['outer'])
 for nm in nms:
  lib=base.scopes()[f'{f}/{nm}'];fit,q=lib['fit'],lib['query'];m=np.isin(i,q)
  assert not set(spec[q])&set(spec[fit]) and np.isin(z['donor'][m][z['legal'][m]],fit).all()
  assert not (ss[m]!='').any();ss[m]=nm
 assert (ss!='').all() and len(set(zip(i,c)))==N==len(set(i))*5
 assert len(set(spec[i]))==dict(train=44,val=22,refit=66,pub=22,pubcal=11)[role]
 if role=='pub':
  idx=z['neural'];src='PhysRoute.neural'
 elif role=='pubcal':
  import core
  assert (half!=int(h)).all()
  tau=float(experts.cfg(O/f'configs/cal{f}_{p}.json')[int(h)]['neural']['tau'])
  idx=core.hard(z,z['neural_s'],tau)[1];src='PhysRoute.hard'
 elif role=='val':
  l=experts.cfg(O/f'configs/lock{f}.json')['neural']
  src='f%d_t%d.pt'%(f,l['trial']);path=C/f'{key}_neural.npz'
  if path.is_file():
   a=base.read(path);idx=a['idx'];assert np.array_equal(a['i'],i) and np.array_equal(a['c'],c)
  else:
   raise FileNotFoundError('Validation uses projected archives in the public snapshot. See README.md.')
 else:
  pref=np.array([1,2,0]);idx=pref[z['legal'][:,pref].argmax(1)];src='split LP: R1>R2>D (no nested teacher)'
 y=z['ys'][rr,idx]
 assert np.all(z['legal'][rr,idx]|~z['legal'].any(1)) and y.shape==(N,625) and np.isfinite(y).all()
 z.update(anchor=y,idx=idx,scope=ss,stream=np.full(N,st),species=spec[i],half=half,ids=ids)
 if not (K/(key+'_role.json')).exists():
  base.js(K/(key+'_role.json'),dict(input=str(fn.relative_to(R.parent)),anchor_source=src,stream=st,views=N,scope=nms,counts=np.bincount(idx,minlength=3),species=sorted(set(spec[i])),sample_ids=sorted(set(ids))))
 return z
if __name__=='__main__':
 for key in sys.argv[1:]:
  a=load(key);print(key,len(a['i']),flush=True)
  if key=='val0':
   for k,(i,y) in enumerate(zip(a['i'],a['anchor'])):
    res=base.truth(int(i)).evaluate(y,details=True)
    if res[1]:
     j=a['idx'][k]; donor=a['donor'][k,j]
     new=base.measure(int(i),y)
     with np.load(D/'cache/val0.npz') as b:np.testing.assert_allclose(new,b['met'][k,j],atol=1e-7)
     assert np.allclose(a['sig'][k,j]+a['bg'][k],y,atol=1e-7)
     rec=dict(row=k,i=i,c=a['c'][k],species=a['species'][k],idx=j,donor=base.corpus()['ids'][donor],sample=a['ids'][k],points=len(y),support=a['support'][k,j].sum(),metric=new,hits=res[1]);base.js(K/'smoke.json',rec);print(rec);break
