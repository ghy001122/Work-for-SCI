"""Offline numerical replay, independent of the original workstation and training runtime."""
from pathlib import Path
import os,sys,math,importlib.util,json,csv,re,itertools,subprocess
from collections import Counter
from functools import lru_cache
from datetime import datetime,timezone
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import spectra,voi,paper_tables
from spectra import R,O,D,W,df
import numpy as np,pandas as pd
@lru_cache(None)
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def jread(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def equal(a,b):
 a,b=float(a),float(b)
 return a==b or math.isfinite(a) and math.isfinite(b) and abs(a-b)<1e-12
def disclosures(p):
 ledger=p/('evidence/numbers.csv' if p==O else 'evidence/claims.csv')
 reports={};n=0
 for row in rows(ledger):
  doc=p/row['document'];src=p/row['source']
  if doc not in reports:reports[doc]=doc.read_text(encoding='utf8').splitlines()
  x=float(rows(src)[int(row['data_row'])-1][row['column']])
  assert x==float(row['value' if p==O else 'raw']) and format(x,row['fmt'])==row['printed'],row
  assert row['printed'] in reports[doc][int(row['line'])-1],row
  n+=1
 assert n==(1674 if p==O else 1123)
 return n
def supplement():
 text={file:(R/file).read_text(encoding='utf8') for file in ['README.md','SUPPLEMENT.md']}
 checked=0
 for r in rows(R/'numbers.csv'):
  val=rows(R/r['source'])[int(r['record'])-1][r['column']]
  assert float(val)==float(r['value']) and format(float(val),r['format'])==r['printed'] and r['printed'] in text[r['document']],r
  checked+=1
 assert checked==136
 return checked
def endpoints(root,calc,out):
 keys=rows(root/'tables/endpoints.csv')
 archived=rows(root/'scores/goal_report.csv')
 assert len(keys)==len(archived)==len(calc)==46
 # Read original reported cells by key, independent of the checker's one-column endpoint table.
 for item in keys:
  sel=item['row_key']
  sel=json.loads(sel) if sel.startswith('{') else {'row_key':sel}
  matches=[r for r in rows(root/item['source']) if all(r[k]==str(v) for k,v in sel.items())]
  assert len(matches)==1,(item,len(matches))
  assert float(matches[0][item['column']])==float(item['value']),item
 folder=out/('Omega' if root==O else 'Delta')
 for sub in ('tables','scores'):(folder/sub).mkdir(exist_ok=True,parents=True)
 frames=[]
 for item in keys:
  k=item['metric'];raw=calc[k];diff=float(raw)-float(item['value'])
  assert math.isfinite(float(raw)) and abs(diff)<1e-12,(k,diff,raw,item['value'])
  frames.append(dict(**item,recomputed=raw,difference=diff))
 data=pd.DataFrame(frames)
 data.to_csv(folder/'paired_values.csv',index=False,float_format='%.17g')
 data[['metric','recomputed']].rename(columns={'recomputed':'value'}).to_csv(folder/'tables/endpoints.csv',index=False,float_format='%.17g')
 (folder/'scores/metrics.json').write_bytes((root/'scores/metrics.json').read_bytes())
 cp=subprocess.run([sys.executable,'-B','-X','utf8',str(root/'protocol/check_goal.py'),'--run',str(folder)],cwd=folder,capture_output=True,encoding='utf8')
 assert cp.returncode==1,(cp.returncode,cp.stdout,cp.stderr)
 fresh=rows(folder/'scores/goal_report.csv')
 assert len(fresh)==46
 for a,b in zip(fresh,archived):
  for k in ['metric','group','target','op','stretch','main_status','stretch_status']:assert a[k]==b[k],(a,b)
  assert a['main_status']!='MISSING' and equal(a['value'],b['value'])
 result=dict(status='reproduced',count=len(fresh),source_table_errors=0,max_abs_error=float(abs(data.difference).max()),
  checker_exit=cp.returncode,main_met=sum(t['main_status']=='MET' for t in fresh),
  stretch_met=sum(t['stretch_status']=='MET' for t in fresh),stretch_count=sum(bool(t['stretch']) for t in fresh))
 assert (result['main_met'],result['stretch_met'],result['stretch_count'])==((7 if root==O else 12),0,8)
 return result
def coverage(root):
 q=df(root/'tables/uq.csv')
 side=df(root/'scores/g3_split.csv.gz');main=df(root/'scores/g3_empirical.csv.gz')
 c=[];folds=range(4)
 for f in folds:
  cal=df(root/'locks/g3_uq'/f'f{f}_split_cal.csv.gz')
  inner=df(root/'locks/g3_uq'/f'f{f}_inner_position.csv.gz')
  held=side[side.fold==f]
  assert not set(cal.species)&set(held.species) and cal.species.nunique()==held.species.nunique()==22
  for level in [.8,.9]:
   for joint in [True,False]:
    part=cal if joint else cal[np.isfinite(cal.error)]
    test=held if joint else held[np.isfinite(held.error)]
    train=np.sort(part.groupby('species').error.max().to_numpy())
    rank=math.ceil((len(train)+1)*level)
    radius=np.r_[train,np.inf][rank-1]
    test=test.groupby('species').error.max().to_numpy()
    c.append(dict(track='split_joint' if joint else 'split_matched',scope='degraded',fold=str(f),level=level,
      rank=rank,radius=radius,n_test=len(test),coverage=np.mean(test<=radius),detected_coverage=np.mean((test<=radius)&np.isfinite(test))))
   train=np.sort(inner.error[np.isfinite(inner.error)])
   rank=math.ceil((len(train)+1)*level)
   radius=np.r_[train,np.inf][rank-1]
   block=main[(main.fold==f)&(main.level==level)]
   assert len(block) and (block.radius==radius).all()
   np.testing.assert_array_equal(abs(block.nu-block.associated)<=radius,block.covered)
 for level in [.8,.9]:
  for typ in ('split_joint','split_matched'):
   entries=[r for r in c if r['level']==level and r['track']==typ]
   assert len(entries)==4
   count=sum(r['n_test'] for r in entries)
   c.append(dict(track=typ,level=level,scope='degraded',fold='all',n_test=count,
       **{k:sum(r[k]*r['n_test'] for r in entries)/count for k in ('coverage','detected_coverage')}))
  block=main[main.level==level]
  for s,v in [('all',block),('clean',block[block.c==0]),('degraded',block[block.c>0])]:
   for f,b in [('all',v),*list(v.groupby('fold'))]:
    c.append(dict(track='empirical',scope=s,level=level,fold=str(f),targets=len(b),n_test=int(b.detected.sum()),
      coverage=b.loc[b.detected,'covered'].mean(),detected_coverage=b.covered.mean()))
 assert len(q)==len(c)==50
 for r in c:
  t=q
  for k in ['track','scope','level','fold']:t=t[t[k]==r[k]]
  assert len(t)==1
  for k in r.keys()-{'track','scope','level','fold'}:
   assert equal(t[k].iloc[0],r[k]),(root,k,r,t.to_dict())
 return c
def independent():
 p=D/'independent'
 event=jread(p/'UNBLIND_EVENT.json');res=jread(p/'RESULT.json')
 assert event['sequence']==res['n_events']==1 and event['event_id']==res['event_id']
 # No target vectors, quarantine access or event writes. Only the original assignment and observation ledgers.
 ids=df(p/'identities.csv');obs=df(p/'observations.csv')
 assert len(ids)==45 and len(obs)==63 and not ids.duplicated(['specimen_id','reference_cm']).any()
 assert len(set(obs.specimen_id))==9 and obs.species.nunique()==8
 scores={}
 for name,group in obs.groupby('model'):
  hit=ids[name].notna()
  assert ((ids.loc[hit,name]-ids.loc[hit,'reference_cm']).abs()<=8).all()
  assert not ids.loc[hit].duplicated(['specimen_id',name]).any()
  for row in group.itertuples():
   subset=ids[ids.specimen_id==row.specimen_id]
   assert (len(subset),subset[name].notna().sum())==(row.nref,row.tp)
   assert row.fp==(0 if pd.isna(row.unmatched_cm) else len(str(row.unmatched_cm).split('|')))
  z=group.groupby('species')[['tp','fp','nref']].sum().sort_index()
  scores[name]=2.*z.tp/(z.tp+z.fp+z.nref)
  summary,=[a for a in rows(p/'summary.csv') if a['stratum']=='all' and a['model']==name]
  for k,v in dict(f1=scores[name].mean(),tp=z.tp.sum(),fp=z.fp.sum(),rmse=group.groupby('species').rmse.mean().mean()).items():assert equal(summary[k],v)
 diff=(scores['Delta']-scores['S']).to_numpy()
 pval=np.mean(np.abs(np.asarray(list(itertools.product([-1,1],repeat=len(diff))))@diff/len(diff))>=abs(diff.mean())-1e-12)
 ix=np.random.default_rng(20261217).integers(len(diff),size=(10000,len(diff)))
 lo,hi=np.quantile(diff[ix].mean(1),[.025,.975])
 result=dict(delta=diff.mean(),exact_p=pval,lower95=lo,upper95=hi)
 for k,x in result.items():assert equal(x,res['primary'][k])
 return dict(species=8,specimens=9,events=1,scope='from the existing assignment and observation ledgers only',**result)
def checks_after_lock(output):
 # Retain the original decimals in the comparison, including strict inequalities.
 pairs=[]
 for a,b in zip(rows(O/'scores/goal_report.csv'),rows(D/'scores/goal_report.csv'),strict=True):
  key=['group','metric','op','target','stretch']
  assert all(a[k]==b[k] for k in key)
  row={k:a[k] for k in key+['description']}
  for name,item in [('Omega',a),('Delta',b)]:
   row.update({name+'_'+k:item[k] for k in ['value','margin','main_status','stretch_status']})
  pairs.append(row)
 pd.DataFrame(pairs).to_csv(output/'comparison.csv',index=False)
 if (R/'comparison.csv').exists():assert rows(output/'comparison.csv')==rows(R/'comparison.csv')
 t=df(R/'native/timings.csv');summary=df(R/'native/summary.csv')
 assert len(t)==36 and len(summary)==6 and (t.n==8).all()
 assert (t.matching_peak_sets==8).all() and (t[t.arm!='S'].identical_actions==8).all()
 np.testing.assert_allclose(t.ms_per_input,t.elapsed_s*1000/t.n,rtol=0,atol=1e-12)
 for s in summary.itertuples():
  chunk=t[(t.arm==s.arm)&(t.sim_rows==s.sim_rows)]
  assert len(chunk)==chunk.rep.nunique()==s.batches==6
  assert equal(chunk.ms_per_input.median(),s.median_ms_per_input)
  assert equal(chunk.max_abs_error.max(),s.max_abs_error)
  assert chunk.different_points.max()==s.max_different_points
 species=df(R/'seed_evidence/species.csv');seed=df(R/'seed_evidence/scores.csv')
 assert species.species.nunique()==len(species)==88 and len(seed)==9
 for r in seed.itertuples():
  assert r.views==536
  for k in ['first','auc']:assert equal(species[r.method+'_'+k].mean(),getattr(r,k))
 groups=df(R/'seed_evidence/agreement.csv')
 blend=groups[groups.agreement_basis=='blend'].set_index('group')
 parts=blend.loc[['unanimous','disagree']]
 assert parts.n.sum()==536 and equal(parts.macro_share.sum(),1)
 assert equal(parts.contribution_to_fused_gap.sum(),seed.set_index('method').loc['blend_ensemble','first_minus_prior'])
 return dict(timing_batches=len(t),timing_groups=len(summary),seed_score_rows=len(seed),
             seed_species=len(species),informative_views=536,comparison_rows=len(pairs))
def main():
 if not __debug__:raise RuntimeError('Assertions are required. Remove the -O option.')
 output=R/'receipts'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
 output.mkdir(parents=True,exist_ok=False)
 print('Offline verification',output,flush=True)
 locks=[p/f for p in [O,D] for f in ('locks/GENERATOR.json','locks/SEALED.json','scores/goal_report.csv')]+[D/'independent/UNBLIND_EVENT.json']
 before=[p.read_bytes() for p in locks]
 vals,mechanism,waves=spectra.score()
 pd.DataFrame(waves).to_csv(output/'wavelengths.csv',index=False,float_format='%.17g')
 info=dict(arms={},diagnostics=mechanism,paired_wave_rows=len(waves),additional_species=independent())
 for name,folder in [('Omega',O),('Delta',D)]:
  vals[name].update(voi.evaluate(folder))
  a=endpoints(folder,vals[name],output)
  a['printed_references']=disclosures(folder)
  cov=coverage(folder)
  pd.DataFrame(cov).to_csv(output/name/'coverage.csv',index=False)
  a['coverage_rows']=len(cov);info['arms'][name]=a;print(name,a,flush=True)
 info.update(supplement_printed_references=supplement(),after_lock=checks_after_lock(output),paper_tables=paper_tables.make(output/'paper_tables'),new_unblind_events=0,new_training=0)
 assert before==[p.read_bytes() for p in locks]
 info.update(locks_unchanged=True,verified=True,performance_targets_met=False)
 (output/'verification.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n',encoding='utf8')
 print('PASS: both archived results reproduced. Goal checkers returned 1 for performance.',flush=True)
 return output
if __name__=='__main__':main()
