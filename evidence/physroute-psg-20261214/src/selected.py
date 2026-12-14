"""Record selected *validation* successes separately; never imported by inference."""
from policy import *
import csv
rows=[];caps=[]
for f in range(4):
 l=experts.cfg(K/f'lock{f}.json')
 if l['PSG']['enabled']:
  key=f'val{f}';z=load(key);m=base.read(C/f'{key}_m1.npz')
  for method in ['PSG','MLP']:
   if not l[method]['enabled']:continue
   op=l[method];assert op['stage']=='A'
   pr=base.read(C/f"{key}_{method}_e{op['epoch']}.npz")
   for j in np.flatnonzero((pr['score']>=op['tau']).any(1)):
    y,ac,why=render.release(z['anchor'][j],pr['mu'][j],m['w'][j],pr['area'][j],pr['score'][j],op['tau'],m['valid'][j])
    tr=base.truth(int(z['i'][j]));o,hh,_=render.score(tr,z['anchor'][j]);q,af,_=render.score(tr,y)
    for u in np.flatnonzero(ac):
     src=np.flatnonzero(m['member_ok'][j,u]);don=m['donor'][j,src]
     rows.append(dict(fold=f,method=method,split='validation only',sample_id=z['ids'][j],species=z['species'][j],
         condition=base.COND[z['c'][j]],family=u,center=m['mu'][j,u],mu=pr['mu'][j,u],area=pr['area'][j,u],
         score=pr['score'][j,u],threshold=op['tau'],donors=';'.join(base.corpus()['ids'][don]),
         gained=';'.join(f'{t}:{af[t]}' for t in af.keys()-hh.keys()),netTP=q[0]-o[0],netFP=q[1]-o[1]))
 for p in (0,1):
  with np.load(R/f'sealed/pub{f}_{p}.npz') as a:
   for h in (0,1):
    ms=a['half']==h
    for mth in ('PSG','MLP','Det'):
     for b in BUD:
      s=mth+'_'+b;v=a[mth+'_score'][ms][a['valid'][ms]];tau=a[s+'_tau'][ms][0]
      caps.append(dict(fold=f,point=['fp130','fp100'][p],dest=h,method=mth,budget=b,views=int(ms.sum()),active=l[mth]['enabled'],tau=tau,
       max_score=v.max() if l[mth]['enabled'] else None,candidates=len(v),passed=int((v>=tau).sum()),accepted=int(a[s+'_accepted'][ms].sum())))
pd.DataFrame(rows).to_csv(T/'validation_edits.csv',index=False)
pd.DataFrame(caps).to_csv(T/'release_counts.csv',index=False)
print(rows)
