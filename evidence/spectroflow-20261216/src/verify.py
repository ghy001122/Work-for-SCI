"""Standalone post-release cross-check. Reads only source tables and sealed arrays.
Run from a local copy of the research tree. No imports from model code.
"""
import json,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
S=Path(__file__).resolve().parents[1];T=S/'tables'
def check():
 a=pd.read_csv(T/'views.csv');d=pd.read_csv(T/'identities.csv')
 r=pd.read_csv(T/'performance.csv');w=pd.read_csv(T/'trials.csv');summary={}
 for f in range(5):
  x=w[w.scope==f]
  assert len(x)==(108 if f==4 else 81) and x.grad.min()>0 and x.update_l2.min()>0
  assert (x.groupby(['inner','config']).seed.nunique()==3).all() and len(x.config.unique())==9
  assert len(list((S/'models'/f'refit{f}').glob('*.pt')))==6
  b=json.loads((S/f'models/b{f}/lock.json').read_text())
  assert (S/b['model']).is_file()
  if f<4:
   with np.load(S/f'sealed/f{f}.npz') as z:
    assert z['y'].shape==(200,625) and z['window_y'].shape==(160,625)
    assert np.all(np.diff(z['energy'],axis=-1)<=1e-4)
    assert np.allclose(z['prob'].sum((1,2)),1,atol=1.e-5)
    assert (z['prob'][~z['legal']]==0).all()
    for j,i in enumerate(z['i']):
     assert (a[(a.fold==f)&(a.row==j)].i==i).all()
 for model,g in a.groupby('model'):
  assert len(g)==800 and g.i.nunique()==160 and g.species.nunique()==88
  assert not g.duplicated(['i','condition']).any()
  assert g[(g.condition=='clean')&g.top1.notna()].species.nunique()==38
  assert g[(g.condition=='clean')&g.top1.notna()].i.nunique()==72
  tp=d.assign(matched=d[model]>0).groupby(['i','condition']).matched.sum()
  counts=g.set_index(['i','condition']).tp
  assert (tp.reindex(counts.index,fill_value=0)==counts).all()
  diffs=[]
  for row in r[r.model==model].itertuples():
   sub=g[g.condition!='clean'] if row.condition=='degraded' else g[g.condition==row.condition]
   assert len(sub)==row.views and sub.tp.sum()==row.tp and sub.fp.sum()==row.fp
   stats=[]
   for _,z in sub.groupby(['species','condition']):
    t=z.tp.sum();n=z.truth.sum();b=z.fp.sum()
    stats.append([2*t/(t+b+n) if t+b+n else 1,b/len(z),z.rmse.mean(),z.zero.mean(),z.top1.mean(),t/n if n else np.nan])
   actual=np.nanmean(stats,axis=0)
   diffs.append(abs(actual-[row.f1,row.macro_fp,row.rmse,row.zero,row.top1,row.recall]).max())
  summary[model]=max(diffs)
 assert max(summary.values())<1.e-10
 g3=pd.read_csv(S/'results/g3/full_summary.csv').set_index('arm')
 for k,old in [('W','W'),('StageA','StageA'),('SpectroFlow','SpectroFlow'),('template','Loose')]:
  q=r[(r.model==old)&(r.condition=='degraded')].iloc[0];v=g3.loc[k]
  assert q.tp==v.TP and q.fp==v.FP and abs(q.f1-v.F1)<1e-10
 flow=pd.read_csv(S/'results/g3/fixed_summary.csv')
 assert set(flow.arm)==set(['template','half','full','reg','ot','cfm']) and len(flow.n.unique())==1
 e=pd.read_csv(T/'external_observations.csv');score=pd.read_csv(T/'external_scores.csv')
 for n in [303,305]:
  v=e[e.model=='SpectroFlow']
  if n==303:v=v[~v.repaired]
  assert (v.species.nunique(),v.specimen_id.nunique(),len(v))==(n,n+89,n+431)
  h=v.groupby(['species','wave'])[['tp','fp','fn']].sum()
  x=(2*h.tp/(2*h.tp+h.fp+h.fn)).fillna(1).groupby(level=0).mean().mean()
  assert abs(score[(score.model=='SpectroFlow')&(score.cohort==n)&(score.wavelength==0)].macro_f1.item()-x)<1e-10
 voi=pd.read_csv(T/'voi.csv')
 assert (voi.paired_repeats==10000).all()
 assert len(voi[(voi.condition=='four')&(voi.policy=='joint')])==6
 st=pd.read_csv(T/'stress.csv')
 for m in ['W','Wplus','SpectroFlow']:
  b=st[st.model==m].set_index('unit').f1
  v=(b[['Low05','Low15','Low20']].mean()+b[['Mid10','High10']].mean()+b['SNR15']+b['Mask10+20'])/4
  assert abs(b.four_category-v)<1.e-10
 report=dict(passed=True,level='independent count pooling and identity checks; same upstream detector, no refitting',error=summary,internal=len(a),external=len(e),inner=288,mlp_inner=36,deployment_inner=108)
 print(report)
if __name__=='__main__':check()
