"""Recover rank and deletion calibration gaps on the legal inner OOF rows of the frozen systems.
No outcome-dependent score or fitted model is created. No external input is needed.
"""
import os,sys,json
from pathlib import Path
R=Path(__file__).resolve().parent;D=R.parents[1]/'spectroflow_delta'
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
sys.path.insert(0,str(D/'src'))
from delta_menu import menu,forward,read,train,fold,hard,fitgrp,expit
import pandas as pd,numpy as np
from functools import lru_cache
@lru_cache(None)
def load(n,recipe):
 obs=read(D/'cache/obs'/(n+'.npz'))
 m=menu(n,recipe,obs)
 raw=forward(fitgrp(n),obs,recipe)
 post=expit(raw[:,:,:,:2]).mean(0)
 prob=np.where(obs['keep'],post[:,:,0],.88*post[:,:,0]+.12*post[:,:,1])
 alpha=[0,.75,.55,.85][recipe]
 np.testing.assert_allclose((alpha*prob+(1-alpha)*obs['simple']).clip(.001,.999),m['score'],atol=1e-7,rtol=0)
 lab=read(D/'cache/train'/(n+'.npz'),'i c target known sp')
 for k in ['i','c']:np.testing.assert_array_equal(lab[k],obs[k])
 return obs,m,prob,lab
def main():
 choices=json.loads((D/'locks/GENERATOR.json').read_text(encoding='utf8'))['choices']
 out=[];drop=[]
 for f,p in enumerate(choices):
  q=p['Delta'];r=q['recipe'];rows=[];losses=[]
  for n in train(fold(f)):
   o,m,prob,t=load(n,r)
   decisions,_=hard(m,[q[k] for k in ('add','drop','swap')])
   for j,(sp,c) in enumerate(zip(t['sp'],o['c'])):
    row=dict(species=sp,c=c)
    sel=o['valid'][j]&~o['keep'][j]
    known=t['known'][j].astype(bool);y=t['target'][j].astype(bool)
    assert not y[~known].any()
    if decisions[j] in [1,3]:
     k=int(m['ids'][j,2])
     assert k>=0 and o['keep'][j,k] and m['score'][j,k]==m['value'][j,2]
     losses.append(dict(**row,risk_score=m['score'][j,k],known=known[k],match=int(y[k])))
    if not ((y&sel).any() and ((~y)&known&sel).any()):continue
    for name,arr in [('prior',o['simple']),('post',prob),('blend',m['score'])]:
     s=arr[j];a=s[sel&y];b=s[sel&~y&known]
     row[name+'_auc']=((a[:,None]>b)+.5*(a[:,None]==b)).mean()
     k=np.flatnonzero(sel)[np.argmax(s[sel])]
     row[name+'_first']=float(y[k])
     if name=='blend':assert k==m['ids'][j,0]
    rows.append(row)
  z=pd.DataFrame(rows);u=pd.DataFrame(losses)
  for scope,which in [('clean',lambda v:v.c==0),('degraded',lambda v:v.c>0)]:
   a=z.loc[which(z)]
   b=a.groupby(['species','c']).mean().groupby(level=0).mean()
   res=b.mean().to_dict()
   out.append(dict(panel=f,recipe=r,scope=scope,views=len(a),species=len(b),**res,
    auc_delta=res['blend_auc']-res['prior_auc'],first_delta=res['blend_first']-res['prior_first']))
   v=u.loc[which(u)];w=v[v.known]
   drop.append(dict(panel=f,recipe=r,scope=scope,selected=len(v),known=len(w),hits=w.match.sum(),observed=w.match.mean(),
    mean_score=w.risk_score.mean(),gap=w.match.mean()-w.risk_score.mean()))
 for title,rows in [('inner_ranks',out),('inner_deletion',drop)]:
  z=pd.DataFrame(rows);z.to_csv(R/(title+'.csv'),index=False);print(z.round(5).to_string(index=False))
if __name__=='__main__':main()
