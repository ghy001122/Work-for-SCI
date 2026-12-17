"""Internal mechanistic replay only, after scoring. No policy eligibility or updates.
Cross-species, same-view reassignment of local IR with candidates, full-view evidence,
and validity fixed. Also test zero signed graph messages without changing the node data.
A single 2026 draw uses a shared specimen permutation across the five conditions.
"""
from delta_menu import *
from release_delta import settings
import pandas as pd
from eval_delta import g,core,save as export
def intervene(o,n,seed):
 d=data(n);groups=SP[d['i']]
 rows=np.arange(len(groups)).reshape(5,-1)
 assert np.all(d['i'][rows]==d['i'][rows[0]]) and np.all(d['c'][rows]==np.arange(5)[:,None])
 rng=np.random.default_rng(seed)
 for _ in range(5000):
  order=rng.permutation(rows.shape[1])
  if np.all(groups[rows[0,order]]!=groups[rows[0]]):break
 else:raise RuntimeError('No permutation')
 ix=rows[:,order].ravel()
 x=d['x'][ix];m=d['m'][ix]
 center=np.rint((o['mu']-374)/2).astype(int)
 loc=(center[:,:,None]+np.arange(-8,9)).clip(0,x.shape[1]-1)
 sub=np.arange(len(x))[:,None,None],loc
 old=o['valid']&(o['features'][:,:,46]>0)
 mask=old&m[sub].all(-1)
 new=dict(o);new['local']=o['local'].copy();new['features']=o['features'].copy()
 a=x[sub];b=(sm(x,m,1.7)-sm(x,m,12))[sub]
 new['local'][mask]=np.stack([a,b],2)[mask]
 new['features'][:,:,47:51][mask]=np.stack([a[:,:,8],a.max(-1),b.max(-1),b.min(-1)],-1)[mask]
 assert np.allclose(o['features'][:,:,47],o['local'][:,:,0,8])
 assert np.allclose(o['features'][:,:,50],o['local'][:,:,1].min(-1))
 return new,old.sum(1),mask.sum(1),d['i'][ix]
def run():
 assert (L/'SEALED.json').is_file() and (D/'independent/RESULT.json').is_file()
 generated=[]
 for f in range(4):
  r,cost,*_=settings(f)
  p=read(P/'core'/f'f{f}.npz');n=str(p['name']);a=read(C/'obs'/(n+'.npz'))
  b,old,count,other=intervene(a,n,np.random.SeedSequence([2026,f]))
  for label,obs in [('released',a),('foreign_local_IR',b),('zero_signed_edges',dict(a,edge=np.zeros_like(a['edge'])))]:
   start=time.perf_counter();z=menu(n,r,obs);action,_=hard(z,cost)
   y=z['specs'][np.arange(len(action)),action];sec=time.perf_counter()-start
   if label=='released':
    np.testing.assert_array_equal(p['y'],y);np.testing.assert_array_equal(z['score'],p['score'])
   sc=abs(z['score']-p['score'])*a['valid']
   generated.append((f,label,p,y,action,other,old,count,sc,z['ids'],sec))
 # Open development references after all forward passes.
 m=read(g.R/'inputs2026.npz','ids species fold y ym')
 refs={i:g.Truth(m['y'][i],m['ym'][i]) for i in range(len(m['ids']))}
 rec=[];tim=[]
 for f,label,p,y,action,other,old,count,sc,ids,sec in generated:
  tim.append(dict(fold=f,variant=label,n=len(action),seconds=sec,cached_batch_ms_per_row=1000*sec/len(action)))
  for j,(i,c) in enumerate(zip(p['i'],p['c'])):
   t=refs[i];hits,bad,_,rmse=core.evaluate(y[j],t)
   rec.append(dict(variant=label,fold=f,condition=core.CONDS[c],i=i,specimen=m['ids'][i],species=m['species'][i],
    source_specimen=m['ids'][other[j]] if label=='foreign_local_IR' else m['ids'][i],
    valid_local=old[j],swapped=count[j] if label=='foreign_local_IR' else 0,max_score_difference=sc[j].max(),
    changed_score=int(sc[j].max()>1e-6),changed_first=int(ids[j,0]!=p['candidate_indices'][j,0]),
    changed_action=int(action[j]!=p['action'][j]),changed_y=int(np.any(y[j]!=p['y'][j])),tp=len(hits),fp=len(bad),
    nref=sum(len(v) for _,_,v in t.sections),rmse=rmse))
 v=pd.DataFrame(rec);export(v,'interventions',D/'scores');export(tim,'probe_time')
 rows=[]
 for scope in ['clean','degraded','mask10','mask25','snr20','snr10']:
  b=v[v.condition!='clean'] if scope=='degraded' else v[v.condition==scope]
  w=b.groupby(['fold','species','condition','variant'])[['tp','fp','nref']].sum()
  w['f1']=(2*w.tp/(w.tp+w.fp+w.nref)).fillna(1)
  z=w.f1.unstack('variant').groupby(['fold','species']).mean()
  boot=core.draws(z.index.get_level_values(0).to_numpy())
  for arm,t in b.groupby('variant'):
   d=z.released-z[arm];q=np.quantile(boot@d.to_numpy()/len(z),[.025,.975])
   rows.append(dict(scope=scope,variant=arm,n=len(t),f1=z[arm].mean(),released_minus_probe=d.mean(),lo95=q[0],hi95=q[1],
    **t[['valid_local','swapped','changed_score','changed_first','changed_action','changed_y','tp','fp']].sum().to_dict()))
 df=pd.DataFrame(rows);export(df,'interventions')
 print(df.head(6).to_string(index=False))
if __name__=='__main__':run()
