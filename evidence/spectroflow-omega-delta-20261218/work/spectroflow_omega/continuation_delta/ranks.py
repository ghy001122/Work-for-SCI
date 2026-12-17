"""Post-lock examination of the average versus the first decision. No new rankings enter inference."""
from pathlib import Path
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
R=Path(__file__).resolve().parent
D=R.parents[1]/'spectroflow_delta'
sys.path.insert(0,str(D/'src'))
from delta_menu import read
sys.path.insert(0,str(R/'review_tools'))
import frozen_geometry as g
from delta_menu import forward,fitgrp,expit
import json
import pandas as pd,numpy as np
def get(p):
 return pd.read_csv(D/p,float_precision='round_trip')
def metrics(data,field):
 v=data.sort_values([field,'k'],ascending=[False,True])
 y=v.safe.to_numpy(bool);supported=v.supported.to_numpy(bool)
 assert y.any() and (~y&supported).any() and supported[y].all()
 x=v[field].to_numpy()
 # Each method orders its own negative candidates. These disjoint contributions sum to its AUC.
 pos=x[y];neg=x[~y&supported]
 frac=((pos[:,None]>neg[None,:])+.5*(pos[:,None]==neg[None,:])).mean(0)
 out=dict(auc=frac.mean(),first=y[0],first_support=supported[0],first_known=v.known.iloc[0],
          first_supported_only=y[supported][0],first_proxy=v.proxy.iloc[0],rr=1/(1+np.argmax(y)),
          best_safe_rank=int(1+np.argmax(y)),top3=y[:3].any(),top5=y[:5].any(),top10=y[:10].any())
 for a,b,name in [(0,1,'top_neg'),(1,3,'neg2_3'),(3,10,'neg4_10'),(10,None,'neg11plus')]:
  out[name]=frac[a:b].sum()/len(neg)
 assert abs(sum(out[z] for z in ('top_neg','neg2_3','neg4_10','neg11plus'))-out['auc'])<1e-12
 return out
def main():
 t=get('scores/candidate_templates.csv').query('c>0').copy()
 assert len(t)==19914 and t.rerender.all()
 r=get('scores/candidate_ranks.csv').query("task=='addition' and c>0").set_index(['fold','row'])
 recipes=json.loads((D/'locks/GENERATOR.json').read_text(encoding='utf8'))['choices']
 nets=[]
 for f in range(4):
  n='t'+'0123'.replace(str(f),'')+f'_q{f}_strict'
  recipe=recipes[f]['Delta']['recipe']
  o=read(D/'cache/obs'/(n+'.npz'))
  logits=forward(fitgrp(n),o,recipe)
  pr=expit(logits[:,:,:,:2]).mean(0)
  net=.88*pr[:,:,0]+.12*pr[:,:,1]
  blend=[0,.75,.55,.85][recipe]
  part=t[t.fold==f]
  selection=(part.row.to_numpy(),part.k.to_numpy())
  np.testing.assert_allclose((blend*net+(1-blend)*o['simple']).clip(.001,.999)[selection],part.score,atol=1e-7,rtol=0)
  t.loc[t.fold==f,'posterior']=net[selection]
 info=read(D.parent/'spectroflow_omega/continuation_delta/score_inputs/development.npz','ids species fold y ym')
 truth={i:g.Truth(info['y'][i],info['ym'][i]) for i in range(160)}
 p={f:read(D/'cache/obs'/('t'+'0123'.replace(str(f),'')+f'_q{f}_strict.npz'),'i c S grid') for f in range(4)}
 records=[];mismatches=[];bands=[]
 for (f,row),z in t.groupby(['fold','row']):
  z=z.copy();i=int(z.i.iloc[0]);c=int(z.c.iloc[0])
  assert i==p[f]['i'][row] and c==p[f]['c'][row] and info['fold'][i]==f
  tr=truth[i];_,pairs,_=tr.evaluate(p[f]['S'][row],True)
  remain=np.array([180+2*v for l,u,ix in tr.sections for v in ix if 180+2*v not in dict(pairs)])
  grid=p[f]['grid'][row,z.k.to_numpy(int)]
  z['known']=tr.mask[(grid[:,None]+np.arange(-4,5)).clip(0,624)].all(1)
  z['proxy']=(np.abs(180+2*grid[:,None]-remain[None,:])<=8).any(1)&z.known
  assert np.array_equal(z.detected,180+2*grid)
  for pop,v in [('all',z),('neural_first',z[z.chosen_first==1]),('rule_first',z.sort_values(['simple_score','k'],ascending=[False,True]).head(1))]:
   a=v.known;b=v.safe.eq(1);w=v.proxy
   mismatches.append(dict(pool=pop,total=len(v),known=a.sum(),safe=b.sum(),safe_outside_known=(~a&b).sum(),
     supported=v.supported.sum(),TP=(a&b&w).sum(),FP=(a&~b&w).sum(),FN=(a&b&~w).sum(),TN=(a&~b&~w).sum()))
  if not z.safe.any():continue
  assert z.supported.sum()>z.safe.sum()
  ref=r.loc[(f,row)]
  item=dict(fold=f,c=c,sp=z.species.iloc[0])
  for arm,col in [('N','score'),('P','simple_score')]:
   v=metrics(z,col)
   prev='neural' if arm=='N' else 'rule'
   for k in ['first','auc']:assert abs(ref[prev+'_'+k]-v[k])<1e-12
   item.update({arm+'_'+k:float(a) for k,a in v.items()})
  item.update({'U_'+k:float(a) for k,a in metrics(z,'posterior').items()})
  records.append(item)
 u=pd.DataFrame(records)
 assert len(u)==536
 scores=pd.DataFrame(mismatches).groupby('pool').sum()
 assert (scores.known==scores[['TP','FP','FN','TN']].sum(axis=1)).all()
 scores.to_csv(R/'label_agreement.csv')
 sp=u.groupby(['fold','sp','c']).mean().groupby(level=[0,1]).mean()
 assert len(sp)==88
 rng=np.random.default_rng(2026)
 ix=np.hstack([rng.integers(22*i,22*(i+1),size=(10000,22)) for i in range(4)])
 ov=get('tables/common_ranking.csv').set_index('metric')
 res=[]
 for k in [s[2:] for s in sp.columns if s.startswith('N_')]:
  a=sp['N_'+k];b=sp['P_'+k];d=(a-b).to_numpy()
  lo,hi=np.quantile(d[ix].mean(1),[.025,.975])
  if k in ov.index:
   np.testing.assert_allclose([a.mean(),b.mean(),d.mean(),lo,hi],ov.loc[k,['neural','rule','difference','lo95','hi95']].to_numpy(float),atol=1e-12,rtol=0)
  res.append(dict(metric=k,n=len(u),n_species=len(sp),neural=a.mean(),rule=b.mean(),diff=d.mean(),lo=lo,hi=hi))
 out=pd.DataFrame(res)
 out.to_csv(R/'ranking_depth.csv',index=False)
 pairs=[]
 for x,y,label in [('U','P','posterior_minus_rule'),('N','U','blend_minus_posterior')]:
  for k in ('auc','first','top3','top5','top10'):
   a=sp[x+'_'+k];b=sp[y+'_'+k];d=(a-b).to_numpy()
   lo,hi=np.quantile(d[ix].mean(1),[.025,.975])
   pairs.append(dict(comparison=label,metric=k,views=len(u),species=len(sp),a=a.mean(),b=b.mean(),diff=d.mean(),lo=lo,hi=hi))
 pd.DataFrame(pairs).to_csv(R/'branch.csv',index=False)
 u['gap']=u.N_auc-u.P_auc
 u['status']=np.where(u.N_first==1,np.where(u.P_first==1,'both','neural'),np.where(u.P_first==1,'physical','neither'))
 for label,v in u.groupby('status'):
  bands.append(dict(safe_first=label,views=len(v),higher_auc_neural=(v.gap>1e-12).sum(),lower_auc_neural=(v.gap< -1e-12).sum(),
    ties=(abs(v.gap)<=1e-12).sum(),unsupported_neural=(v.N_first_support==0).sum(),unsupported_rule=(v.P_first_support==0).sum(),
    median_rank_neural=v.N_best_safe_rank.median(),median_rank_rule=v.P_best_safe_rank.median()))
 pd.DataFrame(bands).to_csv(R/'ranking_cross.csv',index=False)
 print(out.round(6).to_string(index=False));print(scores.to_string());print(pd.DataFrame(bands).to_string(index=False))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Run without -O')
 import tempfile
 import pandas as pd
 original_dir=R
 with tempfile.TemporaryDirectory() as folder:
  R=Path(folder)
  main()
  outputs=list(R.glob('*.csv'))
  assert len(outputs)==4
  for target in outputs:
   old,new=[pd.read_csv(path,float_precision='round_trip') for path in (original_dir/target.name,target)]
   pd.testing.assert_frame_equal(old,new,atol=1e-10,rtol=0,check_exact=False)
  print('PASS',len(outputs),'tables')
