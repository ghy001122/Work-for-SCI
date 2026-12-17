"""No labels or outcome-based choices allowed in this module."""
from delta_menu import *
import datetime,hashlib
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def settings(f):
 choice=load(L/'GENERATOR.json')['choices'][f]
 def param(z):return [z[k] for k in ('add','drop','swap')]
 r=choice['Delta']['recipe']
 arms=load(D/'calibration'/f'f{f}r{r}.json')['arms']
 return r,param(choice['Delta']),param(choice['Rule']),(arms,choice['Simple']['ordinal'])
def minimal(o):return {k:o[k] for k in 'i c y k_risk logits name'.split()}
def direct(n):
 dest=P/'direct'/(n+'.npz')
 if dest.is_file():return
 out=publish(n,1,[.32,.20,.08])
 save(dest,**minimal(out))
def inner(f):
 dest=P/'inner'/f'f{f}.npz'
 if dest.is_file():return
 parts=[]
 for n in train(fold(f)):
  o=publish(n,*settings(f)[:2]);q=int(n.split('_')[1][1])
  part=minimal(o)
  save(P/'inner'/f'f{f}_q{q}.npz',**part)
  parts.append({k:part[k] for k in ('i','c','y')})
 save(dest,**cat(parts));print('INNER',f,flush=True)
def predict(n):
 start=time.perf_counter()
 if n=='new':dest=D/'independent/predictions.npz';f=4
 else:
  f=int(n.split('_')[1][1]);dest=P/('external' if f==4 else 'stress' if n.endswith('_stress') else 'core')/f'f{f}.npz'
 if dest.is_file():return
 out=publish(n,*settings(f))
 if n=='new':
  out['ids']=read(files(n)['upstream'],'ids')['ids']
 out['seconds']=np.array(time.perf_counter()-start)
 for k in ('y','Simple','Rule','no_shift'):assert np.isfinite(out[k]).all() and out[k].min()>=0
 save(dest,**out);print(n,'action',np.bincount(out['action'],minlength=5),'s',round(float(out['seconds']),2),flush=True)
def seal():
 import stat
 paths0=[L/'GENERATOR.json',L/'voi/priorities.json',L/'g3_uq/complete.json',D/'independent/predictions.npz',D/'independent/ROSTER_LOCK.json']
 scope=[]
 for name in release_names():
  f=int(name.split('_')[1][1]);dest=P/('external' if f==4 else 'stress' if name.endswith('_stress') else 'core')/f'f{f}.npz'
  x=read(dest,'i c axis y Simple Rule no_shift');ids=read(files(name)['shared'],'i c')
  for k in ('i','c'):np.testing.assert_array_equal(ids[k],x[k])
  np.testing.assert_array_equal(x['axis'],AX)
  for k in ('y','Simple','Rule','no_shift'):assert x[k].shape==(len(x['i']),625) and np.isfinite(x[k]).all()
  scope.append(dict(name=name,n=len(x['i'])))
 assert not (D/'independent/UNBLIND_EVENT.json').exists()
 bound=paths0+sorted(P.rglob('*.npz'))+sorted((L/'voi').glob('*.npz'))+sorted((L/'g3_uq').glob('f*.json'))
 doc=dict(utc=utc(),scope=scope,method='Delta',controls=['Simple','Rule','no_shift','S','W','Omega'],sha256={p.relative_to(D).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in bound})
 for p in bound:p.chmod(stat.S_IREAD)
 write(L/'SEALED.json',doc);print('seal',scope)
if __name__=='__main__':
 assert (L/'GENERATOR.json').is_file() and not (L/'SEALED.json').exists()
 if sys.argv[1]=='main':local_process(predict,release_names()+['new'],4)
 if sys.argv[1]=='inner':local_process(inner,[0,1,2,3],4)
 if sys.argv[1]=='direct':
  from omega_upstream import conformal
  local_process(direct,[n for f in range(4) for n in conformal(f)],4)
 if sys.argv[1]=='seal':seal()
