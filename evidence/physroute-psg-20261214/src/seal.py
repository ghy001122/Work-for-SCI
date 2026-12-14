"""Opposite-half thresholds, then prediction-only releases and three preregistered IR swaps."""
from policy import *
from scipy.optimize import linear_sum_assignment
import datetime,hashlib
S=R/'sealed'
def permute(z,seed):
 rng=np.random.default_rng(seed);p=np.arange(len(z['i']))
 for h in (0,1):
  a=np.where((z['half']==h)&(z['c']==0))[0];sp=z['species'][a]
  r,c=linear_sum_assignment(rng.random((len(a),len(a)))+1000*(sp[:,None]==sp[None]))
  mp=dict(zip(z['i'][a[r]],z['i'][a[c]]))
  row={(i,k):j for j,(i,k) in enumerate(zip(z['i'],z['c']))}
  for j in np.where(z['half']==h)[0]:p[j]=row[mp[z['i'][j]],z['c'][j]]
 assert (z['species'][p]!=z['species']).all() and len(set(p))==len(p)
 return p
def pred(key,z,m,method,opt,perm=None):
 if not opt['enabled']:
  a=np.zeros(m['valid'].shape);return dict(mu=m['mu'],score=a,area=a)
 if method=='Det':return det(m)
 from fit import predict
 import torch
 torch.set_num_threads(1)
 return predict(key,method,opt['epoch'],perm=perm,z=z,m=m,stageB=opt['stage']=='B')
def calibrate(f,lock):
 rows=[]
 for p in (0,1):
  for h in (0,1):
   dest=K/f'cal{f}_{p}_{h}.json'
   if dest.exists():continue
   key=f'pubcal{f}_{p}_{h}';z=load(key);m=base.read(C/f'{key}_m1.npz')
   cal={}
   for method in ['PSG','MLP','Det']:
    opt=lock[method]
    if not opt['enabled']:
     cal[method]={b:dict(tau='inf',reason='locked fallback') for b in BUD}
     continue
    pr=pred(key,z,m,method,opt)
    g=evaluate(z,m,pr,method,opt['epoch']);g['fold']=f;g['point']=['fp130','fp100'][p];g['dest']=h
    rows.append(g)
    cal[method]={b:choice(g,b) for b in BUD}
   if rows:pd.concat(rows).to_csv(T/f'calibration{f}_{p}_{h}.csv',index=False)
   rows=[];base.js(dest,cal)
   print(key,[(k,v['near']['tau']) for k,v in cal.items()],flush=True)
def seal(f,p,lock):
 key=f'pub{f}_{p}';path=S/(key+'.npz')
 if path.exists():return path
 z=load(key);m=base.read(C/f'{key}_m1.npz')
 out={k:z[k] for k in ['i','c','half','ids','species','idx','anchor','ys']}
 out.update({k:m[k] for k in ['w','mu','valid','donor','g_count','families','member_ok','members','member_src']})
 cs=[experts.cfg(K/f'cal{f}_{p}_{h}.json') for h in (0,1)]
 for method in ['PSG','MLP','Det','Swap0','Swap1','Swap2']:
  role='PSG' if method.startswith('Swap') else method
  ix=permute(z,7026+int(method[-1])) if role!=method else None
  if ix is not None:out[method+'_map']=ix
  pr=pred(key,z,m,role,lock[role],ix)
  for k in ('mu','area','score'):out[method+'_'+k]=pr[k]
  if 'soft' in pr:out[method+'_soft']=pr['soft']
  if 'suppress' in pr:
   out['old']=m['old']
   if 'parts' not in out:out['parts']=render.decompose(z,m)
   out[method+'_suppress']=pr['suppress']
  for b in BUD:
   name=method+'_'+b
   tau=np.array([float(cs[h][role][b]['tau']) for h in z['half']])
   anchors=z['anchor']
   if 'suppress' in pr:
    rem=[render.suppress(y,m['old'][j],out['parts'][j],pr['suppress'][j],tau[j]) for j,y in enumerate(anchors)]
    anchors,sup,why=map(np.stack,zip(*rem));out[name+'_initial']=anchors
    out[name+'_sup']=sup;out[name+'_sup_reason']=why
   records=[render.release(y,pr['mu'][j],m['w'][j],pr['area'][j],pr['score'][j],tau[j],m['valid'][j]) for j,y in enumerate(anchors)]
   y,a,r=map(np.stack,zip(*records));assert np.isfinite(y).all() and y.min()>=-1.e-7 and (y[~a.any(1)]==anchors[~a.any(1)]).all()
   if not lock[role]['enabled']:r[m['valid']]='inner_fallback'
   out[name+'_y']=y;out[name+'_accepted']=a;out[name+'_reason']=r;out[name+'_tau']=tau
 base.write(path,**out);print('sealed',path.name,flush=True);return path
if __name__=='__main__':
 assert not (K/'SEALS.json').exists()
 locks=[experts.cfg(K/f'lock{f}.json') for f in range(4)]
 for f,l in enumerate(locks):calibrate(f,l)
 paths=[seal(f,p,l) for f,l in enumerate(locks) for p in (0,1)]
 base.js(K/'SEALS.json',dict(time=datetime.datetime.now().astimezone().isoformat(),files={a.name:hashlib.sha256(a.read_bytes()).hexdigest() for a in paths}))
