"""Trace compactness, lock choices, effective gradients, pilot and release costs."""
from om import *
import pandas as pd
def saveframe(path,rows):
 df=pd.DataFrame(rows)
 df.to_csv(path,index=False,float_format='%.17g',na_rep='NA')
def traces():
 trained=[];sel=[];dual=[];steps=[];summary=[]
 for suffix in 'FH':
  for directory in sorted(W.glob(suffix+'*')):
   t=directory.name[1:]
   for p in sorted(directory.glob('*_*.json')):
    d=load(p);trace=np.array(d['trace']);seed=int(p.stem.split('_')[-1]);head=p.stem.split('_')[0]
    assert p.with_suffix('.pt').exists() and (np.isfinite(trace)).all()
    label=('Quality' if head=='quality' else 'F' if suffix=='F' else d['arch'])
    group='shared' if head=='quality' else str(d['r']) if suffix=='F' else d['group']
    core=(group=='1' and label in ['F','H'] and len(t)>=(2 if suffix=='F' else 3))
    rec=dict(stage=label,group=group,fit_groups=t,seed=seed,core=int(core),n_species=22*len(t),scopes='|'.join(train(t)),fit_log=p.relative_to(O).as_posix(),
       n_steps=len(trace),first=trace[0,0],last=trace[-1,0],min_grad=trace[:,1].min(),
       change=sum(d['updates'].values()),seconds=d['seconds'],parameters=d['parameters'],gpu=d['device'],bytes=d['cuda_peak'])
    assert rec['change']>0 and 'V100' in rec['gpu']
    trained.append(rec)
    if label=='F':
     assert all(sum(u for n,u in d['updates'].items() if n.startswith(tag))>0 for tag in ['cross','message','alt','keep','render','shift','family_score','reachable'])
    if suffix=='H':
     for ep,v in enumerate(trace):
      fields='loss grad entropy clean mask10 mask25 snr20 snr10 clean_mfp deg_mfp deg_ufp gap1 gap2 gap3 prior1 prior2 prior3 dual1 dual2 dual3 K T A B C retrieval'.split()
      assert len(fields)==len(v)
      dual.append(dict(fit=rec['fit_log'],epoch=ep+1,**dict(zip(fields,v))))
 for f in range(4):
  for line in ['proxy','f']:
   p=W/'voi'/f'{line}{f}.json';d=load(p)
   for a in d['fits' if line=='proxy' else 'models']:
    trace=a['trace']
    trained.append(dict(stage='VOI_'+line,group=str(a['config']['round']),fit_groups=fold(f),seed=a['seed'],core=0,n_species=a['species'],scopes='OOF fold '+str(f)+' q='+str(a.get('q','all'))+' hold='+str(a.get('hold','all')),fit_log=p.relative_to(O).as_posix(),n_steps=trace[-1]['step'],first=trace[0]['total'],last=trace[-1]['total'],min_grad=min(v['norm'] for v in trace),change=sum(a['updates'].values()),seconds=a['seconds'],parameters=a['parameters'],bytes=a['peak_bytes'],gpu=a['device']))
 for f in range(5):
  lock=load(L/f'f{f}.json')
  for a in lock['grid']+[lock['controls']['S'],lock['controls']['W']]+lock['controls']['grid']:
   sel.append(dict(f=f,fit=fold(f),arch=a['arch'],group=a['group'],bias=a['bias'],selected=int(a==lock['main']),selected_simple=int(a==lock['Simple']),score=a['score'],violation=a['violation'],deg=a['deg'],tp=a['tp'],fp=a['fp'],**dict(zip('clean mask10 mask25 snr20 snr10'.split(),a['conditions'])),**dict(zip(['clean_mfp','deg_mfp','deg_ufp'],a['rates'])),**dict(zip('KTABC',a['counts']))))
 assert sum(x['core'] for x in trained)==48
 saveframe(T/'training.csv',trained);saveframe(O/'side/jobs.csv',[x for x in trained if not x['core']]);saveframe(T/'selection.csv',sel)
 saveframe(T/'dp_trajectories.csv',dual)
 a=pd.DataFrame(trained)
 a.groupby(['stage','group'],as_index=False).agg(fits=('seed','size'),parameters=('parameters','max'),seconds=('seconds','sum'),peak_bytes=('bytes','max'),min_update=('change','min')).to_csv(T/'cost.csv',index=False)
 print(len(a),a.groupby('stage').size().to_dict(),round(a.seconds.sum(),2))
def times():
 rows=[]
 for p in [*sorted((P/'core').glob('*.npz')),*sorted((P/'stress').glob('*.npz')),*sorted((P/'jitter').glob('*.npz')),*sorted((P/'external').glob('*.npz'))]:
  d=read(p,'name elapsed action i')
  role=str(d['name']);r=paths(role)['shared'].parent/'READY.json';up=load(r) if r.exists() else {}
  n=len(d['i']);secs=float(d['elapsed'])
  rows.append(dict(role=role,section=p.parent.name,n=n,edits=int((d['action']!=0).sum()),forward_s=secs,upstream_s=up.get('total_s'),reused=up.get('reused_rows',0) if up else n,
   ms_per_view=1000*secs/n,combined_ms_per_view=1000*(secs+up['total_s'])/n if up else np.nan))
 saveframe(T/'runtime.csv',rows)
if __name__=='__main__':
 traces()
 if (L/'SEALED.json').is_file():times()

