"""Selection by complete held-out training panels. No outer results are accepted."""
from decision import *
from htrain import getpanel
from omega_kit.controls import apply_policy
from omega_kit.budget_dp import LIMITS
import datetime
def loadblock(name,k,menu=False):
 p=cache('Hmenus' if menu else 'H',name)
 with np.load(p) as a:return {n[2:]:a[n] for n in a.files if n.startswith(k+'_')}
def direct():
 for t in scopes(2):
  for q in '0123':
   if q in t:continue
   name=role(t,q);p=P/'direct'/(name+'.npz')
   if p.exists():continue
   z=loadblock(name,'1');z.update(loadblock(name,'1',True))
   save(p,**hard(name,logits(t,'1',z),z,'direct'))
   print('direct',name,flush=True)
def report(p,a,k,bias,arch):
 r=p.hard_score(torch.tensor(a,dtype=torch.long))
 rates=r.rates.tolist();f=r.condition_f1.tolist()
 score=.3*f[0]+.5*np.mean(f[1:])+.1*(f[2]+f[4])
 gap=sum(max(0.,x/y-1) for x,y in zip(rates,LIMITS))
 return dict(group=k,bias=bias,arch=arch,conditions=f,score=float(score),deg=float(np.mean(f[1:])),rates=rates,violation=gap,tp=int(r.degraded_tp),fp=int(r.degraded_fp),counts=np.bincount(a,minlength=5).tolist())
def sortkey(a):return (a['violation']>0,a['violation'],-a['score'],-a['tp'])
def weak_score(d):
 from scipy.signal import find_peaks
 from omega_kit import physics as ph
 scores=[]
 for b,s,w in zip(d['bases'],d['smooth'],d['W']):
  ix=np.setdiff1d(ph.peak_indices(w),ph.peak_indices(s))
  if not len(ix):scores.append(-1.);continue
  terms=[]
  for y in b[[6,7,4]]:
   jj,h=find_peaks(y,prominence=0.);v=h['prominences']
   terms.append(np.max(np.where((abs(ix[:,None]-jj)<=4)&(v<.1),v,0.),axis=1,initial=0.))
  scores.append(max(np.mean(terms,0)))
 return np.array(scores)
def controls(names,pooled,p):
 from supervise import reference
 d=cat([read(paths(name)['shared'],'i c smooth W bases') for name in names])
 assert np.array_equal(pooled['i'],d['i']) and np.array_equal(pooled['c'],d['c'])
 ref=reference(d['i']);m=weak_score(d);a=np.zeros((len(m),5,3),int)
 for j,i in enumerate(d['i']):
  for k,z in enumerate([d['smooth'][j],d['W'][j]]):
   (tp,fp,_),pr,_=ref[i].evaluate(z,True)
   now=set(dict(pr))
   if k==0:old=now
   a[j,k]=tp,fp,len(old-now)
 cp=getpanel(dict(pooled,tp=a[:,:,0],fp=a[:,:,1],lost=a[:,:,2],valid=np.broadcast_to(np.arange(5)<2,a.shape[:2]).copy()),'cpu')
 s=report(cp,np.zeros(len(m),int),'S','S','S');w=report(cp,np.ones(len(m),int),'W','W','W')
 grid=[report(cp,(m>=cut).astype(int),'Wbudget',cut,'Wbudget') for cut in [1.,.08,.06,.04,.02,0.,-1.]]
 return dict(S=s,W=w,grid=grid,cut=min(grid,key=sortkey)['bias'])
def select(f):
 path=L/f'f{f}.json'
 if path.exists():return
 t=fold(f);names=train(t)
 assert all(str(f) not in fitgrp(n) for n in names)
 grid=[];ctrl=None
 for g in ['1','2','3','0','q']:
  blocks=[loadblock(n,g) for n in names];z=cat(blocks)
  assert len(np.unique(z['sp']))==22*len(t) and set(meta()['fold'][z['i']])==set(map(int,t))
  panel=getpanel(z,'cpu')
  if g=='1':ctrl=controls(names,z,panel)
  for arch in (['H','Simple'] if g in '123' else ['H']):
   raw=np.concatenate([logits(fitgrp(n),g,a,arch) for n,a in zip(names,blocks)],1)
   for bias in OFFSETS:
    a,_=choose(raw,z,bias)
    check=apply_policy(dict(zip(SEEDS,torch.tensor(raw,dtype=torch.float64))),panel.valid,torch.tensor(z['is_t1']),bias)
    np.testing.assert_array_equal(a,check.numpy())
    grid.append(report(panel,a,g,bias,arch))
 h=min([a for a in grid if a['arch']=='H' and a['group'] in '123'],key=sortkey)
 simple=min([a for a in grid if a['arch']=='Simple' and a['group']==h['group']],key=sortkey)
 bestsimple=min([a for a in grid if a['arch']=='Simple'],key=sortkey)
 sides={g:min([a for a in grid if a['group']==g],key=sortkey) for g in ['q','0']}
 when=datetime.datetime.now(datetime.timezone.utc).isoformat()
 lock=dict(time=when,scope=t,names=names,grid=grid,main=h,Simple=simple,SimpleOwn=bestsimple,controls=ctrl,**sides)
 write(path,lock)
 print('lock',f,h['group'],h['bias'],h['counts'],'OOF feasible',not h['violation'],flush=True)
 for name in names:
  g=h['group'];z=loadblock(name,g);z.update(loadblock(name,g,True))
  rec=hard(name,logits(fitgrp(name),g,z),z,h['bias'])
  q=name.split('_')[1][1:];save(P/'inner'/f'f{f}_q{q}.npz',**rec)
if __name__=='__main__':
 if 'direct' in sys.argv:direct()
 else:
  for f in sys.argv[1:]:select(int(f))

