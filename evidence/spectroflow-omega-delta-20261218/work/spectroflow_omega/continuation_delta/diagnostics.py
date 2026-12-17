"""Post-lock diagnostics only. No optimizing, model fitting, prediction export or query-level identifiers."""
import os,sys,json
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
R=Path(__file__).resolve().parent;O=R.parent;D=O.parent/'spectroflow_delta'
sys.path.insert(0,str(D/'src'))
from delta_menu import menu,hard
import numpy as np,pandas as pd
from eval_delta import core,g,read
def load(t,p='scores'):return pd.read_csv(D/p/(t+'.csv'),float_precision='round_trip')
def save(name,v):pd.DataFrame(v).to_csv(R/(name+'.csv'),index=False)
def gallery():
 # Freeze candidate construction before any scoring. Only accepted choices are evaluated.
 lock=json.loads((D/'locks/GENERATOR.json').read_text(encoding='utf8'))['choices']
 menus=[]
 for f in range(4):
  pred=read(D/'predictions/core'/f'f{f}.npz','i c y name action allowed score')
  name=str(pred['name']);base=read(D/'cache/obs'/(name+'.npz'))
  choice=lock[f]['Delta'];m=menu(name,choice['recipe'],base)
  ix,_=hard(m,[choice[k] for k in ('add','drop','swap')])
  np.testing.assert_array_equal(m['allowed'],pred['allowed'])
  np.testing.assert_array_equal(m['score'],pred['score'])
  np.testing.assert_array_equal(ix,pred['action']);np.testing.assert_array_equal(m['specs'][np.arange(len(ix)),ix],pred['y'])
  menus.append((pred,m))
 info=read(g.R/'inputs2026.npz','ids species fold y ym gallery_query')
 h=load('core_retrieval','tables').pivot(index=['fold','species','i','row'],columns='method',values='correct').sort_index()
 assert len(h)==72 and h.notna().all().all()
 caps=np.zeros(len(h),bool);old=np.zeros(len(h),bool);acts=np.zeros(len(h),int)
 branch=np.zeros((len(h),5),bool);admit=np.zeros_like(branch)
 for f,(p,m) in enumerate(menus):
  i=p['i'];truth={k:g.Truth(info['y'][k],info['ym'][k]) for k in np.unique(i)}
  legal=m['allowed'];match=np.stack([core.gallery(f,info,truth,i,m['specs'][:,k])[0] for k in range(5)],axis=1)
  pos=np.flatnonzero(h.index.get_level_values('fold')==f)
  j=h.index.get_level_values('row').to_numpy()[pos]
  assert (p['c'][j]==0).all() and (i[j]==h.index.get_level_values('i')[pos]).all()
  assert np.isfinite(match[j]).all();take=p['action'][j]
  np.testing.assert_array_equal(match[j,0],h.S.to_numpy()[pos]);np.testing.assert_array_equal(match[j,take],h.Delta.to_numpy()[pos])
  branch[pos]=legal[j]&(match[j]==1);admit[pos]=legal[j];acts[pos]=take
  caps[pos]=branch[pos].any(1)
  old[pos]=h.S.to_numpy()[pos]
 def summarize(v,name):
  t=pd.Series(v,index=h.index);rate=t.groupby(level=['fold','species']).mean().mean()
  return dict(set=name,queries=len(t),correct=int(t.sum()),macro_top1=rate,margin=rate-.515,
   new_queries_over_S=int((v&~old).sum()),losses_from_S=int((old&~v).sum()))
 ret=[]
 for name,arms in [('S',['S']),('Delta',['Delta']),('veto',['S','Delta']),('five_published',['S','Delta','Simple','Rule','NoShift']),
                    ('published_plus_old',['S','Delta','Simple','Rule','NoShift','D','R1','R2','W','Omega']),
                    ('all_archived',list(h.columns))]:
  ret.append(summarize(h[arms].max(axis=1).to_numpy().astype(bool),name))
 ret.append(summarize(caps,'full_legal_menu'))
 save('retrieval',ret)
 rows=[]
 for k,label in enumerate(['K','T','A','B','C']):
  sel=acts==k;current=h.Delta.astype(bool).to_numpy()
  rows.append(dict(slot=label,available=int(admit[:,k].sum()),right_if_always_taken_when_available=int(branch[:,k].sum()),
   potentially_rescues_S=int((branch[:,k]&~old).sum()),released=int(sel.sum()),correct_both=int((sel&current&old).sum()),
   wrong_both=int((sel&~current&~old).sum()),loses=int((sel&old&~current).sum()),gains=int((sel&~old&current).sum())))
 save('retrieval_slots',rows);print(pd.DataFrame(ret).to_string(index=False))
def shift():
 v=load('g3_shift_views').query("arm=='reg'").copy();assert len(v)==640
 z=v[v.category=='unique'].copy()
 assert len(z)==193
 z['step']=z.mu-z.template_mu;z['error']=z.local_target-z.template_mu
 np.testing.assert_allclose(z.continuous_gain,abs(z.error-z.step)-abs(z.error),atol=1e-10)
 rows=[]
 for label,a in [('all_unique',z),('center',z[z.error==0]),('inside_nonzero',z[(z.error!=0)&(abs(z.error)<=8)]),
                 ('inside_inclusive',z[abs(z.error)<=8]),('outside_to16',z[abs(z.error)>8])]:
  rows.append(dict(stratum=label,n=len(a),n_species=a.species.nunique(),toward=int((a.error*a.step>0).sum()),
   away=int((a.error*a.step<0).sum()),no_move=int((a.step==0).sum()),
   lower_error=int((a.continuous_gain<0).sum()),higher_error=int((a.continuous_gain>0).sum()),
   before=a.template_ae.mean(),after=a.continuous_ae.mean(),delta_mae=a.continuous_gain.mean(),sum_delta_ae=a.continuous_gain.sum(),
   changed_detection=a.changed_detected.sum(),gained=a.n_gained.sum(),lost=a.n_lost.sum(),net=a.delta_tp.sum()))
 save('shift_distance',rows)
 # Minimal number of regressed centres that, if returned to template, could repair BOTH
 # position and net TP. Exact maximum error saving by number of reversions and saved TP.
 # delta_tp measures fixed-proposal counts, not released shifts. Ignore no-target cases only after checking.
 assert (v[v.category!='unique'].delta_tp==0).all()
 d={(0,0):0.}
 for a,b in zip(z.continuous_gain,z.delta_tp):
  if a<=0 and b>=0:continue
  for (n,hit),e in sorted(list(d.items()),reverse=True):
   k=(n+1,hit-int(b));d[k]=max(d.get(k,-np.inf),e+a)
 out=[];total=z.continuous_gain.sum();tp=z.delta_tp.sum()
 for n in range(len(z)+1):
  opts=[(e,hit) for (count,hit),e in d.items() if count==n and tp+hit>0]
  if opts:
   e,hit=max(opts)
   out.append(dict(reversions=n,best_mae_change_with_positive_net=(total-e)/len(z),net_tp_at_bound=tp+hit,
                    positive_joint=int(total-e<0)))
   if total-e<0:break
 assert out[-1]['positive_joint']==1
 save('shift_reversion',out)
 z=load('g3_identities');u=z[z.historical]
 r=[]
 for title,a in [('historical',u),('same_track',z[z.current]),('all',z)]:
  for name,keys in [('S',['S']),('Delta',['Delta']),('veto',['S','Delta']),('five_published',['S','Delta','Simple','NoShift','Rule'])]:
   hit=a[keys].any(axis=1)
   r.append(dict(scope=title,pool=name,n=len(a),distinct_coverage_upper=int(hit.sum()),shared_S=int((hit&a.S).sum()),
    distinct_new_upper=int((hit&~a.S).sum()),individual_outcome_aware_union=len(keys)>1))
 save('identity_union',r)
 print(pd.DataFrame(rows).to_string(index=False));print('Shift budget',out[-1])
def stress():
 d=load('stress_views');d=d[d.category!='diagnostic']
 assert len(d[d.model=='Delta'])==1760
 keys=['species','unit','repeat','category','specimen_id','n_ref']
 p=d.pivot(index=keys,columns='model',values=['tp','fp','empty','misleading','no_hit'])
 def avg(v):return v.groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,3]).mean().groupby(level=[0,2]).mean().mean()
 rows=[]
 for label,arms in [('Delta',['Delta']),('S',['S']),('R2',['R2']),('veto',['S','Delta']),('five_published',['S','Delta','Rule','Simple','NoShift']),
                    ('five_and_R2',['S','Delta','Rule','Simple','NoShift','R2'])]:
  row=dict(pool=label,n=len(p))
  for k in ['empty','misleading','no_hit']:
   low=p[k][arms].min(axis=1)
   row['min_'+k]=avg(low);row['raw_'+k]=int(low.sum())
  # Independent max-F1 counting oracle. Within each repeat x species, enumerate all attainable
  # joint (TP,FP) counts including every specimen exactly once.
  full=[]
  for (sp,unit,rep,cat),part in p.groupby(level=keys[:4]):
   pairs={(0,0)}
   nref=sum(part.index.get_level_values('n_ref'))
   assert nref>0
   for x in part.index:
    opts={(int(part.at[x,('tp',a)]),int(part.at[x,('fp',a)])) for a in arms}
    pairs={(t+i,b+j) for t,b in pairs for i,j in opts}
   score,neg=max((2*t/(nref+t+b),-b) for t,b in pairs)
   full.append(dict(species=sp,unit=unit,repeat=rep,category=cat,f1=score,fp=-neg))
  cells=pd.DataFrame(full)
  row['max_f1']=avg(cells.set_index(keys[:4]).f1);row['min_fp_at_max_f1']=int(cells.fp.sum())
  row['empty_criterion_possible']=bool(row['min_empty']<=.108728)
  if len(arms)==1:
   orig=load('stress','tables').query("model==@label and unit=='four_category'").iloc[0]
   for k in ['empty','misleading','no_hit']:assert abs(row['min_'+k]-orig[k])<1e-12
   assert abs(row['max_f1']-orig.f1)<1e-12 and row['min_fp_at_max_f1']==orig.fp
  rows.append(row)
 save('stress',rows)
 h=d[d.model=='Delta'].groupby('category').agg(views=('row','size'),gain=('gain','sum'),loss=('loss','sum'),fp_change=('d_fp','sum')).reset_index()
 h['net_tp']=h.gain-h.loss;save('stress_by_type',h)
 print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':
 assert (D/'locks/SEALED.json').is_file() and (D/'scores/goal_report.csv').is_file()
 shift();gallery();stress()
