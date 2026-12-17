"""OOF training data only. Geometry is written independently of matching."""
from physical import *
from collections import Counter
from supervise import reference
def labels(name,x,d,lines):
 assert name in training_names()
 n=len(x['i']);ref=reference(x['i'])
 out={}
 def add(k,dim=(),dtype='f'):out[k]=np.zeros((n,*dim),dtype)
 for k in ['keep_risk','keep_known']:add(k,(2,),bool)
 for k in ['alt_gained','alt_lost','alt_dfp','alt_known']:add(k,(9,),bool if k=='alt_known' else 'f')
 for k in ['family_safe','family_known','reachable','reach_known','shift_target','shift_known','reason']:add(k,(24,),np.int8 if k=='reason' else 'f' if k=='shift_target' else bool)
 for k in ['render_known','render_safe','render_valid']:add(k,(24,11),bool)
 add('renders',(24,11,21))
 add('quadratic',(3,3))
 out['sp']=meta()['sp'][x['i']]
 amp=float(d['amp'])
 for j,(i,s,b,ll) in enumerate(zip(x['i'],d['smooth'],d['bases'],lines)):
  tr=ref[i];m=tr.mask
  base=b[[5,4,3]][:,m]-tr.y[m];out['quadratic'][j]=base@base.T/m.sum()
  (t0,f0,_),pairs,_=tr.evaluate(s,True);hits=set(dict(pairs))
  out['keep_risk'][j]=[not t0,not t0 and f0>0];out['keep_known'][j]=True
  for a in ph.alt_pool(s,b):
   u=ph.EXPERTS.index(a.source);(_,fp,_),pr,_=tr.evaluate(a.y,True);now=set(dict(pr))
   out['alt_known'][j,u]=True
   out['alt_gained'][j,u]=len(now-hits);out['alt_lost'][j,u]=len(hits-now);out['alt_dfp'][j,u]=fp-f0
  old=set(ph.peak_indices(s));targets=[set() for _ in range(24)];reassign=set()
  for l in ll:
   k=l.family;mu=x['mu'][j,k]
   if l.source=='template':centers=[(r,mu+2*r-8) for r in range(9)]
   else:centers=[(9 if l.source=='half' else 10,l.center)]
   for r,cen in centers:
    result=ph._single(s,old,cen,l.width,l.height,amp)
    if result is None:continue
    y,det=result
    out['render_valid'][j,k,r]=True
    out['renders'][j,k,r]=geometry(mu,cen,det,l.width,l.height,s,b)
    if not m[int((det-180)/2)]:continue
    out['render_known'][j,k,r]=True
    (tp,fp,_),pr,_=tr.evaluate(y,True);now=set(dict(pr))
    out['render_safe'][j,k,r]=hits<now and fp<=f0
    if r<9 and tp>t0:
     addset=now-hits;targets[k].update(addset)
     if len(addset)!=1 or {v for v,u in pr if u==det and v not in hits}!=addset:reassign.add(k)
  known=out['render_known'][j];legal=out['render_valid'][j]
  safe=out['render_safe'][j].any(-1);out['family_safe'][j]=safe
  out['family_known'][j]=safe|(legal.any(-1)&(known==legal).all(-1))
  degree=Counter(u for ls in targets for u in ls)
  for k in np.flatnonzero(x['family_valid'][j]):
   complete=(known[k,:9]==legal[k,:9]).all()
   tar=targets[k];out['reachable'][j,k]=bool(tar);out['reach_known'][j,k]=bool(tar) or complete
   if not tar:reason=1 if complete else 2
   elif len(tar)>1:reason=3
   elif k in reassign:reason=4
   elif not complete:reason=5
   elif degree[next(iter(tar))]!=1:reason=6
   else:
    a=next(iter(tar));dx=a-x['mu'][j,k]
    if abs(dx)>8:reason=7
    else:
     test=ph._single(s,old,a,x['width'][j,k],x['height'][j,k],amp);reason=8
     if test is not None and m[int((test[1]-180)/2)]:
      _,new,_=tr.evaluate(test[0],True)
      if len(new)>t0 and (a,test[1]) in new and set(dict(new))-hits==tar:
       out['shift_known'][j,k]=True;out['shift_target'][j,k]=dx;reason=9
   out['reason'][j,k]=reason
 return out
def one(name):
 t=time.perf_counter();assert name in training_names()
 if not cache('F_labels',name).exists():
  d=diskdata(name);x,lines=build(name,d)
  save(cache('F',name),**x)
  y=labels(name,x,d,lines)
  save(cache('F_labels',name),**y)
  print(name,'labels',len(x['i']),int(x['alt_valid'].sum()),int(x['is_t1'].sum()),int(x['family_valid'].sum()),int(y['family_safe'].sum()),int(y['shift_known'].sum()),round(time.perf_counter()-t,2),flush=True)
 jn=name+'_jtrain'
 if not cache('F',jn).exists() and paths(jn)['shared'].exists():
  a,_=build(jn,diskdata(jn));save(cache('F',jn),**a)
  print(jn,'ready',flush=True)
if __name__=='__main__':
 keys=sys.argv[1:];local_process(one,training_names() if keys==['all'] else keys,5)

