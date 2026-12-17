"""How much of the joint clean gate can be reached by choosing from existing spectra?
No label-aware result leaves this script except anonymous aggregate bounds.
"""
import os,sys,json
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
from pathlib import Path
R=Path(__file__).resolve().parent;D=R.parents[1]/'spectroflow_delta'
sys.path.insert(0,str(D/'src'))
from delta_menu import menu,hard,ph
from eval_delta import core,g,read
import numpy as np,pandas as pd
from collections import defaultdict
from fractions import Fraction as Q
from math import lcm

def compress(opts):
 # Weak Pareto dominance is valid for all three clean outcomes.
 return {k for k in opts if not any(x>=k[0] and y<=k[1] and z>=k[2] and (x,y,z)!=k for x,y,z in opts)}
def cells(group):
 reps=[]
 for rows in group.values():
  n=len(rows);q=sum(r[1] for r in rows);nr=sum(r[0] for r in rows)
  assert n>0 and nr>0 and 60%n==0 and (q==0 or 12%q==0)
  opts={(0,0,0)}
  for _,_,choices in rows:
   opts=compress({(a+i,b+j,c+k) for a,b,c in opts for i,j,k in compress(choices)})
  reps.append([(int(b*60/n),int(c*12/q) if q else 0,Q(2*a,a+b+nr)) for a,b,c in opts])
 return reps
def capacity(groups):
 # 60 is lcm(1..5 specimens), 12 is lcm(1..4 queries)
 h=cells(groups);scale=lcm(*(f.denominator for v in h for a,b,f in v));cap=int(Q(1171*88*60,1000))
 lower=sum(min(q[0] for q in a) for a in h)
 limits=dict(clean_cap=1.171,top_goal=.515,clean_goal=.232,macro_fp_min=lower/(60*88))
 if lower>cap:return dict(**limits,feasible=0)
 frontier={(0,0):0}
 for choices in h:
  nxt=defaultdict(lambda:-1)
  for u,v,w in choices:
   m=int(w*scale)
   for (j,q),k in frontier.items():
    if u+j<=cap:nxt[j+u,q+v]=max(nxt[j+u,q+v],k+m)
  # For each hit count discard higher-cost points with equal or lower F1
  best=defaultdict(lambda:-1);frontier={}
  for j,q in sorted(nxt):
   k=nxt[j,q]
   if k>best[q]:best[q]=k;frontier[j,q]=k
 assert len(h)==88
 top=max(q for _,q in frontier)
 clean=max(frontier.values())
 need_f=Q(232,1000)*88*scale;need_r=Q(515,1000)*38*12
 f1pass=[(q,k,j) for (j,q),k in frontier.items() if k>=need_f]
 retpass=[(k,q,j) for (j,q),k in frontier.items() if q>=need_r]
 joint=[(k,q,-j) for (j,q),k in frontier.items() if q>=need_r and k>=need_f]
 a,b,c=max(joint,default=(None,None,None))
 return dict(**limits,macro_top_under_fp=top/(12*38),max_f1_under_fp=clean/(scale*88),
  max_top_under_f1_and_fp=max(x[0] for x in f1pass)/(12*38) if f1pass else None,
  max_f1_under_top_and_fp=max(x[0] for x in retpass)/(scale*88) if retpass else None,
  feasible=int(bool(joint)),joint_f1=a/(scale*88) if joint else None,joint_top=b/(12*38) if joint else None,
  joint_fp=-c/(60*88) if joint else None)
def main():
 assert (D/'locks/SEALED.json').is_file()
 # Original spectrum dictionary, full menu and all unshifted one-line insertions.
 cfg=json.loads((D/'locks/GENERATOR.json').read_text(encoding='utf8'))['choices']
 bank=[]
 for f in range(4):
  p=read(D/'predictions/core'/f'f{f}.npz','name i c y action allowed fixed0 candidate_indices')
  name=str(p['name']);a=read(D/'cache/obs'/(name+'.npz'))
  conf=cfg[f]['Delta'];m=menu(name,conf['recipe'],a)
  ix,_=hard(m,[conf[k] for k in ('add','drop','swap')])
  np.testing.assert_array_equal(ix,p['action']);np.testing.assert_array_equal(m['allowed'],p['allowed'])
  np.testing.assert_array_equal(m['specs'][np.arange(len(ix)),ix],p['y'])
  for j in np.flatnonzero(p['c']==0):
   s=a['S'][j];old=set(ph.peak_indices(s));v=[s,p['y'][j]]
   v.extend(m['specs'][j,m['allowed'][j]])
   stop=len(v);first=None;second=None
   for k in np.flatnonzero(a['valid'][j]&~a['keep'][j]):
    res=ph._single(s,old,float(a['mu'][j,k]),float(a['width'][j,k]),float(a['height'][j,k]),float(a['cap']))
    assert res is not None
    if k==p['candidate_indices'][j,0]:first=len(v);np.testing.assert_array_equal(res[0],p['fixed0'][j])
    if k==p['candidate_indices'][j,1]:second=len(v)
    v.append(res[0])
   assert first is not None
   bank.append((f,int(p['i'][j]),np.asarray(v),stop,first,second))
 assert len(bank)==160 and sum(len(y)-k for _,_,y,k,_,_ in bank)==4718
 # No additional proposals after access to development-gallery outcomes.
 info=read(g.R/'inputs2026.npz','ids species fold y ym gallery_query')
 truth={i:g.Truth(info['y'][i],info['ym'][i]) for i in range(160)}
 names=['S','Delta','veto','five_slots','five_plus_first_template','five_plus_shortlist_templates',
        'single_templates_plus_S','safe_templates_plus_S','five_slots_and_templates','five_slots_and_safe_templates']
 pools={k:defaultdict(list) for k in names}
 cap=defaultdict(list);raw=defaultdict(int)
 for f,i,y,k,first,second in bank:
  assert f==info['fold'][i]
  sp=info['species'][i];query=bool(info['gallery_query'][i]);tr=truth[i]
  matched=core.gallery(f,info,truth,np.full(len(y),i),y)[0]
  assert np.all(np.isfinite(matched)==query)
  rows=[];safe=[]
  for j,s in enumerate(y):
   (hits,fp,_),link,_=tr.evaluate(s,True);refs=set(dict(link))
   if j==0:base=refs;cost=fp
   rows.append((int(hits),int(fp),int(matched[j]) if query else 0))
   if j>=k and refs>base and fp<=cost:
    new=set(ph.peak_indices(s))-set(ph.peak_indices(y[0]))
    assert len(new)==1 and tr.mask[next(iter(new))]
    safe.append(j)
  menu_idxs=list(range(2,k))
  choices=[[0],[1],[0,1],menu_idxs,menu_idxs+[first],menu_idxs+[j for j in [first,second] if j is not None],
           [0]+list(range(k,len(y))),[0]+safe,list(range(2,len(y))),menu_idxs+safe]
  nref=sum(len(t) for _,_,t in tr.sections)
  for key,v in zip(names,choices):
   opts={rows[j] for j in v};pools[key][sp].append((nref,query,opts))
   if query:
    ok=max(c for a,b,c in opts);cap[key].append((sp,ok));raw[key]+=ok
  if query:
   tag='S_correct' if rows[0][2] else 'S_wrong'
   raw[tag]+=1;raw[tag+'_safe']+=int(bool(safe))
   raw[tag+'_safe_correct']+=int(any(rows[j][2] for j in safe))
   raw[tag+'_correct']+=int(any(rows[j][2] for j in range(k,len(y))))
   raw[tag+'_first']+=rows[first][2]
   raw[tag+'_first_safe']+=int(rows[first][2] and first in safe)
   raw[tag+'_templates']+=len(y)-k;raw[tag+'_safe_templates']+=len(safe)
   raw[tag+'_joint_templates']+=sum(rows[j][2] for j in safe)
 out=[]
 for key in names:
  perf=pd.DataFrame(cap[key],columns=['sp','ok']).groupby('sp').ok.mean()
  assert len(perf)==38 and len(cap[key])==72
  x=capacity(pools[key])
  out.append(dict(pool=key,raw_query_hits_max=raw[key],macro_top_max=perf.mean(),**x))
  if key=='S':assert abs(perf.mean()-.48245614035087714)<1e-12
  if key=='five_slots':assert abs(perf.mean()-.5087719298245613)<1e-12
  if key=='Delta':assert abs(x['max_f1_under_fp']-.20402924629947775)<1e-12
 table=pd.DataFrame(out);table.to_csv(R/'gallery_limits.csv',index=False)
 pd.DataFrame([{k:raw[tag+'_'+k] for k in ['safe','safe_correct','correct','first','first_safe','templates','safe_templates','joint_templates']}|dict(state=tag,n=raw[tag]) for tag in ['S_correct','S_wrong']]).to_csv(R/'gallery_overlap.csv',index=False)
 print(table.to_string(index=False));print(dict(raw))
if __name__=='__main__':main()
