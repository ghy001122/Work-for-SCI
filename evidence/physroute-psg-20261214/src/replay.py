"""Standalone CPU closure. Run on the extracted review tree. No upstream fitting."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
import render
from frozen_geometry import Truth
R=Path(__file__).resolve().parents[1];T=R/'tables'
def run():
 s=pd.read_csv(T/'samples.csv');summary=pd.read_csv(T/'summary.csv')
 result={}
 for (pt,b,m),x in s.groupby(['point','budget','model']):
  assert len(x)==800 and x.sample_id.nunique()==160 and x.species.nunique()==88
  assert not x.duplicated(['sample_id','condition']).any()
  assert (x.condition=='clean').sum()==160 and x.groupby('condition').size().eq(160).all()
  assert (x.gained-x.lost==x.d_tp).all() and (x.keep+x.gained==x.tp).all()
  sub=summary[(summary.point==pt)&(summary.budget==b)&(summary.model==m)].set_index('condition')
  deg=x[x.condition!='clean'];g=deg.groupby(['species','condition']);n=g.size()
  cnt=g[['tp','fp','fn']].sum();a=cnt.tp*2;den=a+cnt.fp+cnt.fn
  F=(a/den).fillna(1).mean();FP=(cnt.fp/n).mean()
  q=sub.loc['degraded_mean']
  np.testing.assert_allclose([F,FP,deg.tp.sum(),deg.fp.sum(),g.rmse.mean().mean(),g.zero.mean().mean()],[q.macro_f1,q.actual_fp,q.tp,q.fp,q.rmse,q.zero_rate],atol=1e-12,rtol=0)
  if m=='PSG':
   result[pt+'_'+b]=dict(f1=F,macro_fp=FP,tp=int(deg.tp.sum()),fp=int(deg.fp.sum()),keep=int(deg.keep.sum()),lost=int(deg.lost.sum()),gained=int(deg.gained.sum()),outside=int(deg.outside.sum()),changed=int(x.changed.sum()))
   for f in range(4):
    with np.load(R/f"sealed/pub{f}_{int(pt=='fp100')}.npz") as z:
     y=z['PSG_'+b+'_y'];assert y.shape==(200,625) and np.isfinite(y).all() and (y>=0).all()
     assert np.array_equal(z['anchor'],y)
     assert len(set(zip(z['ids'],z['c'])))==200
 # Verify one fallback through the actual release code and score identity, plus a changed validation example.
 check={}
 for k in ['fallback','validation']:
  with np.load(R/'sealed'/f'{k}_example.npz') as a:
   final,accepted,_=render.release(a['anchor'],a['mu'],a['w'],a['area'],a['score'],float(a['tau']),a['valid'])
   np.testing.assert_allclose(final,a['expected'],rtol=0,atol=1e-12)
   tr=Truth(a['truth'],a['mask']);met,hits,_=tr.evaluate(final,details=True)
   assert sorted(hits)==sorted(map(tuple,a['hits'].tolist()))
   check[k]=dict(id=str(a['id']),accepted=int(accepted.sum()),hits=hits,fp=int(met[1]))
   assert int(accepted.sum())==int(k=='validation')
 assert len(pd.read_csv(T/'peak_species.csv'))==88
 assert result['fp130_near']['changed']==0
 print(json.dumps(dict(verified=True,policies=40,results=result,examples=check,formal_changed_example='NA: no changed output',selection='PhysRoute'),indent=2))
if __name__=='__main__':run()
