"""No new model fits or action search. A posteriori feasibility certificates for already evaluated inner policies.
No outer panel or external performance tables are loaded. No fitted policy or mixture is returned.
"""
from pathlib import Path
from math import isclose
from decimal import Decimal as Dec
import csv,json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
R=Path(__file__).resolve().parent;O=R.parent;D=O.parent/'spectroflow_delta'
def read(p):return pd.read_csv(p,float_precision='round_trip')
F=['clean','degraded','mask25','snr10']
C=['clean_fp','degraded_fp','fp']
targets=np.array([.232,.176,.150,.136])
def certificate(t,cap):
 # Select a WHOLE existing policy at random before evaluating the entire panel.
 # For nonnegative u with sum 1, v>=0: min_i E[(F-target)_i] <=
 # max_j u.(F_j-target)+v.(cap-C_j) whenever E[C]<=cap.
 # Use linprog only to locate a separating plane. Check all points in decimal arithmetic.
 z=t[F].to_numpy()-targets; b=(t[C].to_numpy()-cap)/cap
 objective=np.r_[np.zeros(7),1.]
 res=linprog(objective,A_ub=np.c_[z,-b,-np.ones(len(t))],b_ub=np.zeros(len(t)),A_eq=[np.r_[np.ones(4),np.zeros(4)]],b_eq=[1],bounds=[(0,None)]*7+[(None,None)],method='highs')
 assert res.success
 u=[Dec(str(v)) for v in res.x[:4]];v=[Dec(str(v))/Dec(str(c)) for v,c in zip(res.x[4:7],cap)]
 m=sum(u);u=[q/m for q in u];v=[q/m for q in v];assert all(q>=0 for q in u+v)
 weights=u+[-q for q in v]
 base=[Dec(str(q)) for q in np.r_[targets,cap]]
 bounds=[sum((Dec(str(x))-y)*w for x,y,w in zip(row,base,weights)) for row in t[F+C].itertuples(index=False,name=None)]
 ub=max(bounds)
 assert ub<0 and abs(float(ub)-res.fun)<1e-8
 return dict(upper_min_margin=float(ub),rows=len(t),**{'w_'+f:str(val) for f,val in zip(F+C,u+v)})
def main():
 t=read(D/'tables/inner_search.csv');ref=read(O/'tables/selection_feasibility.csv')
 lock=json.loads((D/'locks/GENERATOR.json').read_text(encoding='utf8'))['choices']
 assert len(t)==3175 and len(lock)==5
 a=[];w=[]
 for i in range(5):
  s=t[t.panel==i].copy()
  assert len(s)==635
  info=ref[ref.panel==i].iloc[0]
  with np.load(D/'cache/dp'/f'f{i}.npz') as z:
   g=z['c'];sp=z['sp'];ng=np.unique(sp).size
   def pool(v):return np.bincount(np.unique(sp,return_inverse=True)[1]*5+g,weights=v).reshape(ng,5)
   t0=z['0_tp'][:,0];f0=z['0_fp'][:,0]
   den=pool(z['nref']+t0+f0);assert np.all(den>0)
   base=(2*pool(t0)/den).mean(0)
   np.testing.assert_allclose([info.S_clean_f1,info.S_degraded_f1],[base[0],base[1:].mean()],rtol=0,atol=1e-12)
   n0=t0[g>0].sum();n=sum(g>0)
  cap=np.array([1.171,.960,550*n/640])
  for kind,u in [('neural',s[(s['mode']!='SimpleArbiter')&(s.recipe>0)]),('all',s)]:
   ok=(u[C]<=cap).all(axis=1)
   assert np.array_equal(ok,u.violation==0)
   f=(u[F]>=targets).all(axis=1);h=u[ok]
   both=lambda m:(h.clean>m[0]+1e-12)&(h.degraded>m[1]+1e-12)
   p=lock[i]['Simple'];q=lock[i]['Rule']
   sw=both([base[0],base[1:].mean()])&both([info.W_clean_f1,info.W_degraded_f1])
   sws=sw&both([p['clean'],p['degraded']])
   a.append(dict(panel=i,pool=kind,species=ng,raw_cap=cap[2],total=len(u),compliant=sum(ok),four_f1_before_caps=sum(f),
    min_fp_if_four=u.loc[f,'fp'].min(),min_clean_fp_if_four=u.loc[f,'clean_fp'].min(),min_deg_fp_if_four=u.loc[f,'degraded_fp'].min(),
    all_four_and_caps=sum(ok&f),positive_over_SW_both=sum(sw),positive_over_SW_Simple_both=sum(sws),
    positive_over_SW_Simple_Rule_both=sum(sws&both([q['clean'],q['degraded']])),s_tp=n0,max_net_tp=h.tp.max()-n0,
    **{'max_'+k:h[k].max() for k in F},best_worst_margin=np.max(np.min(h[F].to_numpy()-targets,axis=1))))
   w.append(dict(panel=i,pool=kind,**certificate(u,cap)))
 pd.DataFrame(a).to_csv(R/'readout.csv',index=False);pd.DataFrame(w).to_csv(R/'separators.csv',index=False)
 print(pd.DataFrame(a).iloc[:,[0,1,5,6,7,10,11,12,13,15]].to_string(index=False))
 print(pd.DataFrame(w).iloc[:,:3].to_string(index=False))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Run without -O')
 import tempfile
 import pandas as pd
 original_dir=R
 with tempfile.TemporaryDirectory() as folder:
  R=Path(folder)
  main()
  outputs=list(R.glob('*.csv'))
  assert len(outputs)==2
  for target in outputs:
   old,new=[pd.read_csv(path,float_precision='round_trip') for path in (original_dir/target.name,target)]
   pd.testing.assert_frame_equal(old,new,atol=1e-10,rtol=0,check_exact=False)
  print('PASS',len(outputs),'tables')
