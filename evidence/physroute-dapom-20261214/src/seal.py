import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch,hashlib,datetime
torch.set_num_threads(1)
from lock import *
import infer,preforward,fourstep
out=R/'sealed';out.mkdir(exist_ok=True)
def q66(f,L):
 t=read(C/f'refit{f}.npz');g=t['glob'];v=g[(t['c']==0)&(g[:,6]==0),3];return np.percentile(v,L['p']) if L['p'] and len(v) else np.inf
def cal(f,p,h,L,q):
 path=K/f'cal{f}_{p}_{h}.json'
 if path.exists():return ex.cfg(path)
 z,a,V,x=preforward.get(f,'cal',p,h);assert (features.outer_ir()['half'][z['i']]!=h).all();m=oracle.score(z,a);r=rule(z,a,q);b=L['menu'][0];D=check(z,a,m,actions.ZERO[a['G_legal'][:,actions.ZERO].argmax(1)]);ref=check(z,a,m,r);rec=dict(destination=h,q=str(q),menu=L['menu'],D=D,ref=ref)
 for arm in ['att','mlp']:
  ep=L[arm]['epoch'];S=infer.get(f,'cal',p,h,arm,z,x,ep)['normal'][0];opts=grid(z,a,m,S,r,b,D,ref,ep,[1.3,1.][p]);w=min(opts,key=order);tau=w['tau'] if w['ok'] else 'inf';rec[arm]=dict(options=opts,tau=tau,status='no_feasible_tau' if not w['ok'] else 'selected_inf' if tau=='inf' else 'selected');print(f,p,h,arm,tau,rec[arm]['status'],flush=True)
 js(path,rec);return rec
def publish(f,p,L,q):
 path=out/f'f{f}_p{[130,100][p]}.npz'
 if path.exists():return path
 menu=L['menu'];on=menu!='A3';b=menu[0] if on else 'G';z,a,V,x=preforward.get(f,'formal',p);r=rule(z,a,q);n=len(r);row=np.arange(n);half=features.outer_ir()['half'][z['i']].astype(int);src=np.load(old/f'cache/pub{f}_{p}.npz');assert all(np.array_equal(z[k],src[k]) for k in ['i','c']);o=dict(i=z['i'],c=z['c'],fold=np.repeat(f,n),half=half,effective_menu=np.repeat(menu,n),graph_enabled=np.repeat(on,n),mlp_enabled=np.repeat(on,n),risk=src['risk'][:,0],risk_cut=src['risk_cut'][:,0],legal=a[b+'_legal'],q66=q)
 def emit(label,idx,bank):
  assert a[bank+'_legal'][row,idx].all();o[label+'_slot']=idx;o[label+'_y']=a[bank+'_y'][row,idx];o[label+'_type']=a[bank+'_type'][row,idx]
 emit('D',actions.ZERO[a['G_legal'][:,actions.ZERO].argmax(1)],'G');emit('Rule',r,'G');emit('G7',simple(z,a,r,L['sign']),'G');emit('H7',simple(z,a,r,L['sign'],V),'H')
 if on:
  cc=[ex.cfg(K/f'cal{f}_{p}_{h}.json') for h in (0,1)]
  for arm,name in [('att','Graph'),('mlp','MLP')]:
   tau=np.array([float(j[arm]['tau']) for j in cc])[half];status=np.array([j[arm]['status'] for j in cc])[half]
   for tag,(S,moved) in infer.get(f,'formal',p,-1,arm,z,x,L[arm]['epoch']).items():
    k,d=best(a,b,S,r);idx=np.where(d>tau,k,r);label=name if tag=='normal' else tag;emit(label,idx,b)
    if moved is not None:o[label+'_permuted']=moved;continue
    o[name+'_S']=S;o[name+'_best']=k;o[name+'_tau']=tau;o[name+'_reason']=np.where(status!='selected',status,np.where(d>tau,'switch',np.where(k==r,'reference','below_tau')))
    if arm=='att':k0,d0=best(a,b,S,r,True);first=np.where(d0>tau,k0,r);pref=k
 else:
  first=pref=actions.ZERO[src['neural']]
  for name in ['Graph','MLP']:
   emit(name,first,b);o[name+'_S']=src['neural_s'];o[name+'_tau']=src['neural_tau'];o[name+'_best']=first;o[name+'_reason']=np.repeat('legacy',n)
  for tag in ['Query','Vote']:
   for j in range(3):label=tag+str(j);emit(label,first,b);o[label+'_permuted']=np.zeros(n,bool)
 o.update(fourstep.prepare(z,a,menu,first,pref,o['Graph_slot'],o['Graph_y']));write(path,**o);print(path,flush=True);return path
if __name__=='__main__':
 assert not (K/'SEALS.json').exists();ls=[ex.cfg(K/f'lock{f}.json') for f in range(4)];qs=[q66(f,L) for f,L in enumerate(ls)]
 for f,L in enumerate(ls):
  if L['menu']!='A3':
   for p in range(2):
    for h in range(2):cal(f,p,h,L,qs[f])
 paths=[publish(f,p,L,qs[f]) for f,L in enumerate(ls) for p in range(2)];js(K/'SEALS.json',dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),files={u.relative_to(R).as_posix():hashlib.sha256(u.read_bytes()).hexdigest() for u in paths},menus=[L['menu'] for L in ls],seed=2026))
