"""Verify cross-fit scopes, training evidence, event chain and numerical replay."""
import csv,sys,hashlib,json,platform,importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parents[1]
def load(p):return json.loads((D/p).read_text(encoding='utf8'))
def csvin(p):return pd.read_csv(D/p,float_precision='round_trip',encoding='utf-8-sig')
def sha(p):return hashlib.sha256((D/p).read_bytes()).hexdigest()
def run():
 seal=load('locks/SEALED.json');config=load('locks/GENERATOR.json')
 assert all(sha(k)==v for k,v in seal['sha256'].items())
 assert sorted(config['seeds'])==[2026,2027,2028]
 ind=load('independent/verification.json');truth=load('independent/RESULT.json');event=load('independent/UNBLIND_EVENT.json')
 assert config['utc']<seal['utc']<load('independent/SEAL.json')['utc']<event['committed_utc']
 assert event['binding']['seal_sha256']==sha('independent/SEAL.json')
 assert event['sequence']==truth['n_events']==ind['event_sequence']==1 and truth['event_id']==event['event_id']==ind['event_id']
 assert ind['counts_and_peak_matches_identical'] and ind['maximum_absolute_numeric_difference']<1e-12
 ctr=load('scores/exchange_check.json');sr=load('evidence/selection_check.json')
 assert sr['matched_rows']==sr['matched_rank_positions']==3175 and sr['matched_locks']==15 and sr['max_abs_error']==0
 assert ctr['diagonal_equal_spectra']==1600 and ctr['same_menu_simple_equal_spectra']==800
 assert load('scores/voi_interval_check.json')['passed'] and load('scores/eval_replay.json')['source_locator_max_error']==0
 for task in ['neural01','dp01']:assert (D/f'logs/{task}.exit').read_text().strip()=='0'
 fits=[];dp=[];labels={}
 for path in sorted((D/'cache/train').glob('*.npz')):
  n=path.stem
  with np.load(path) as z:
   grp=n.split('_')[1][1]
   assert grp not in n.split('_')[0] and len(np.unique(z['sp']))==22
   a=set(z['sp'].tolist())
   assert labels.setdefault(grp,a)==a
 assert len(labels)==4 and len(set.union(*labels.values()))==88
 for path in sorted((D/'fits').glob('*/*.json')):
  s=load(path);scope=s['scope'];logs=np.asarray(s['trace'])
  assert path.with_suffix('.pt').is_file() and np.isfinite(logs).all()
  assert logs.shape[0]==s['steps'] and logs[0,1]>0 and sum(s['updates'].values())>0 and s['species']==22*len(scope)
  assert set(s['names'])=={'t'+scope.replace(q,'')+'_q'+q+('_oof' if len(scope)==4 else '') for q in scope}
  check={}
  for prefix in ['graph','observed','evidence','qkv','fusion']:
   for item in ['grad','updates']:
    z=sum(v for k,v in s[item].items() if k.startswith(prefix+'.'))
    assert z>0
    check[prefix+'_'+item]=z
  fits.append(dict(**{k:s[k] for k in 'scope recipe seed device species samples lr steps parameters seconds'.split()},
   initial=logs[0,0],final=logs[-1,0],gradient=logs[0,1],sum_updates=sum(s['updates'].values()),**check,weight=path.with_suffix('.pt').relative_to(D).as_posix()))
 for path in sorted((D/'calibration').glob('*.json')):
  s=load(path);logs=np.asarray(s['trace']);assert len(logs)==75 and np.isfinite(logs).all() and logs[:,1].max()>0
  assert [x['seed'] for x in s['arms']]==(config['seeds'] if s['r'] else [])
  for a in s['arms']:
   tr=np.asarray(a['trace']);assert len(tr)==75 and np.isfinite(tr).all() and tr[:,1].max()>0
  dp.append(dict(panel=s['f'],recipe=s['r'],seconds=s['seconds'],device=s['device'],steps=len(logs),
    affine_fits=len(s['arms']),initial=logs[0,0],final=logs[-1,0],gradient_max=logs[:,1].max()))
 fit=pd.DataFrame(fits);cal=pd.DataFrame(dp)
 assert len(fit)==99 and len(cal)==20 and cal.affine_fits.sum()==45
 assert fit.groupby(['scope','recipe']).seed.apply(lambda v:sorted(v)==config['seeds']).all()
 fit.to_csv(D/'tables/training.csv',index=False)
 cal.to_csv(D/'tables/calibration.csv',index=False)
 ep=csvin('tables/endpoints.csv')
 replay=pd.concat([csvin('tables/'+p+'_replay.csv') for p in ['eval','voi']])
 report=csvin('scores/goal_report.csv')
 tab=ep.merge(replay,on='metric',validate='one_to_one').merge(report[['metric','value','main_status','stretch_status','group']],on='metric',suffixes=['','_checker'],validate='one_to_one')
 assert len(tab)==len(report)==len(ep)==len(replay)==46 and (tab.value==tab.source_value).all() and (tab.value==tab.value_checker).all()
 assert np.max(abs(tab.value-tab.independent))<1e-12
 assert all(format(x,'.6f')==format(y,'.6f') for x,y in zip(tab.value,tab.independent))
 tab.to_csv(D/'tables/replay46.csv',index=False)
 old=csvin(D.parent/'spectroflow_omega/scores/goal_report.csv')
 assert list(old.metric)==list(report.metric)
 for k in ['target','op','stretch']:assert report[k].equals(old[k])
 goals=[]
 for group,frame in list(report.groupby('group'))+[('all',report)]:
  hist=old if group=='all' else old[old.group==group]
  goals.append(dict(group=group,passed=int((frame.main_status=='MET').sum()),total=len(frame),previous=int((hist.main_status=='MET').sum()),
      stretch_pass=int((frame.stretch_status=='MET').sum()),stretch_total=int(frame.stretch.notna().sum())))
 pd.DataFrame(goals).to_csv(D/'tables/acceptance.csv',index=False)
 ranks=csvin('scores/candidate_ranks.csv').query("task=='addition' and c>0")
 choice=csvin('scores/g3_identities.csv').query("current")
 cross=[]
 for name,x,y in [('first_view',ranks.neural_first.astype(bool),ranks.rule_first.astype(bool)),('expert_miss_identity',choice.Delta,choice.Rule)]:
  cross.append(dict(unit=name,n=len(x),delta_only=(x&~y).sum(),rule_only=(~x&y).sum(),both=(x&y).sum(),neither=(~x&~y).sum()))
 pd.DataFrame(cross).to_csv(D/'tables/discordance.csv',index=False)
 # Compare both ranking criteria on precisely the same views, for diagnosis only.
 same=ranks.dropna(subset=['neural_auc','rule_auc'])
 t=same.groupby(['fold','species','c'])[['neural_first','rule_first','neural_auc','rule_auc']].mean().groupby(level=[0,1]).mean()
 assert t.shape[0]==88
 rng=np.random.default_rng(2026)
 ix=np.hstack([rng.integers(22*i,22*(i+1),size=(10000,22)) for i in range(4)])
 out=[]
 for k in ['auc','first']:
  a,b=t['neural_'+k],t['rule_'+k]
  diff=(a-b).to_numpy()
  q=np.quantile(diff[ix].mean(1),[.025,.975])
  out.append(dict(metric=k,views=len(same),species=len(t),neural=a.mean(),rule=b.mean(),difference=diff.mean(),lo95=q[0],hi95=q[1]))
 pd.DataFrame(out).to_csv(D/'tables/common_ranking.csv',index=False)
 species=csvin('tables/core_species.csv').query("condition!='degraded'")
 ids=['fold','species','condition','n_ref']
 z=species.query("method=='S'").merge(species.query("method=='Delta'"),on=ids,suffixes=['0','1'],validate='one_to_one')
 assert (z.n_ref>0).all() and len(z)==440
 # Exact symmetric decomposition at the species x condition level, not an attainable policy.
 x=2*z.tp1/(z.n_ref+z.tp1+z.fp0);y=2*z.tp0/(z.n_ref+z.tp0+z.fp1)
 z['tp_term']=.5*(x-z.f10+z.f11-y);z['fp_term']=.5*(y-z.f10+z.f11-x)
 z['df1']=z.f11-z.f10;z['dfp']=z.fp1-z.fp0
 z['transition']=np.select([(z.tp0==0)&(z.tp1==0),z.tp0==0,z.tp1==0],['both_zero','first_match','last_lost'],default='both_hits')
 np.testing.assert_allclose(z.tp_term+z.fp_term,z.df1,rtol=0,atol=1e-15)
 z[ids+['transition','tp0','tp1','fp0','fp1','f10','f11','tp_term','fp_term','df1','dfp']].to_csv(D/'scores/count_decomposition.csv',index=False)
 effect=[]
 for scope in ['clean','degraded','mask10','mask25','snr20','snr10']:
  subset=z[z.condition!='clean'] if scope=='degraded' else z[z.condition==scope]
  for k,b in [('all',subset),*subset.groupby('transition')]:
   effect.append(dict(scope=scope,transition=k,cells=len(b),denominator=len(subset),dfp=b.dfp.sum(),
    **{metric:b[metric].sum()/len(subset) for metric in ('tp_term','fp_term','df1')}))
 pd.DataFrame(effect).to_csv(D/'tables/count_decomposition.csv',index=False)
 times=[]
 for path in sorted((D/'predictions').glob('*/*.npz')):
  with np.load(path) as z:
   if 'seconds' in z:times.append(dict(task=path.parent.name,scope=str(z['name']),views=len(z['y']),seconds=float(z['seconds']),per_view_ms=1000*float(z['seconds'])/len(z['y'])))
 pd.DataFrame(times).to_csv(D/'tables/release_timing.csv',index=False)
 meta=dict(fits=len(fit),devices=list(fit.device.unique()),parameters=fit.groupby('recipe').parameters.first().to_dict(),
  fit_seconds=fit.seconds.sum(),dp_panels=len(cal),dp_and_affine_seconds=cal.seconds.sum(),affine_fits=int(cal.affine_fits.sum()),
  seed_set=config['seeds'],locked_files_verified=len(seal['sha256']),event_id=event['event_id'],events=event['sequence'],
  max_replay_difference=float(abs(tab.value-tab.independent).max()),printed_mismatches=0,checker_locator_errors=0,
  inner_policies=sr['matched_rows'],joint_feasible=sr['totals']['joint_pass'],checker_exit=load('evidence/checker.json')['exit_code'],**goals[-1])
 pd.DataFrame([meta]).to_csv(D/'tables/run.csv',index=False)
 meta['replay_runtime']={k:importlib.metadata.version(k) for k in ['numpy','scipy','torch','pandas','scikit-learn','matplotlib']}
 meta['python']=platform.python_version()
 (D/'evidence/receipt.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(meta)
if __name__=='__main__':run()
