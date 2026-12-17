"""Post-lock B_G comparator only. Reads frozen model outputs, never updates the main scores."""
from om import O,T,P,read,write
import omega_validation as g
import omega_core as core
import numpy as np
import pandas as pd
import json
D=O/'side/bg_replay'
Q=O/'scores'
def score():
 assert (D/'SEAL.json').is_file() and (O/'locks/SEALED.json').is_file()
 m=read(g.R/'inputs2026.npz','ids fold species gallery_query y ym')
 original=read(g.R/'history_clean_p0.npz','B_G')['B_G']
 rows=[];refs=[];audit=[]
 for f in range(4):
  supp=read(D/f'f{f}.npz')
  assert np.array_equal(supp['axis'],g.RAMAN)
  truth={i:g.Truth(m['y'][i],m['ym'][i]) for i in np.flatnonzero(m['fold']==f)}
  for track,tag in [('core','strict'),('stress','stress')]:
   d=read(P/track/f'f{f}.npz','i c y S action axis')
   take=supp['cat']==tag
   assert np.array_equal(supp['ids'][take],m['ids'][d['i']])
   assert all(np.array_equal(supp[k][take],d[k]) for k in ('i','c'))
   assert np.array_equal(supp['axis'],d['axis'])
   if tag=='stress':
    u=read(O/'cache/upstream'/('t'+'0123'.replace(str(f),'')+'_q'+str(f)+'_stress')/'upstream.npz','repeat')
    assert np.array_equal(u['repeat'],supp['repeat'][take])
   ys={'Omega':d['y'],'S':d['S'],'B_G':supp['y'][take]}
   if tag=='strict':
    held=d['c']==0
    ids=d['i'][held]
    top_old=core.gallery(f,m,truth,ids,original[ids])[0]
    top_new=core.gallery(f,m,truth,ids,ys['B_G'][held])[0]
    for j,i in enumerate(ids):
     h1,_,p1,_=core.evaluate(original[i],truth[i])
     y=ys['B_G'][held][j]
     h2,_,p2,_=core.evaluate(y,truth[i])
     audit.append(dict(fold=f,specimen=m['ids'][i],max_abs=float(abs(y-original[i]).max()),peaks_changed=int(p1!=p2),
                       matching_changed=int(h1!=h2),query=int(np.isfinite(top_old[j])),
                       retrieval_changed=int(np.isfinite(top_old[j]) and top_old[j]!=top_new[j])))
    # The originally published clean arm remains authoritative.
    ys['B_G'][held]=original[ids]
   for j,(i,c,rep) in enumerate(zip(d['i'],d['c'],supp['repeat'][take])):
    unit=core.CONDS[c] if tag=='strict' else g.UNITS[c]
    cat=('degradation' if c else 'clean') if tag=='strict' else g.CATEGORIES[c]
    attrs=dict(fold=f,track=track,row=j,specimen_id=m['ids'][i],species=m['species'][i],unit=unit,category=cat,repeat=rep)
    b,h=g.score_view(truth[i],ys,j,attrs,d['action'][j]);rows+=b;refs+=h
 a=pd.DataFrame(audit)
 assert len(a)==160 and a['max_abs'].max()<=1e-6 and a['query'].sum()==72
 assert a[['peaks_changed','matching_changed','retrieval_changed']].sum().sum()==0
 v=pd.DataFrame(rows)
 assert len(v)==3040*3 and not v.duplicated(['model','track','specimen_id','unit','repeat']).any()
 keys=['model','fold','species']
 unit=g.species_rates(v,keys+['track','unit','category','repeat']).groupby(level=keys+['track','unit','category']).mean().reset_index()
 main=unit[(unit.track=='stress')&(unit.category!='diagnostic')]
 avg=main.groupby(keys+['category'])[g.STAT].mean().groupby(level=keys).mean().reset_index()
 deg=unit[unit.category=='degradation'].groupby(keys)[g.STAT].mean().reset_index()
 sp=pd.concat([avg.assign(unit=g.MAIN,track='stress'),deg.assign(unit='degraded',track='core'),unit],ignore_index=True)
 core0=pd.read_csv(T/'core.csv',float_precision='round_trip')
 stress0=pd.read_csv(T/'stress.csv',float_precision='round_trip')
 diffs=[];summ=[];checks=[]
 for (track,name),group in sp.groupby(['track','unit']):
  view=v[v.unit==name]
  if name=='degraded':view=v[v.category=='degradation']
  if name==g.MAIN:view=v[(v.track=='stress')&(v.category!='diagnostic')]
  tt=g.report(view,group,track,unit=name)
  assert set(tt.model)=={'B_G','Omega','S'}
  ref=core0[core0.condition==name] if track=='core' else stress0[stress0.unit==name]
  for model in ['Omega','S']+(['B_G'] if name=='clean' else []):
   x=tt[tt.model==model].iloc[0];y=ref[ref.model==model].iloc[0]
   for k in g.STAT+['tp','fp','n_ref']:
    checks.append(abs(x[k]-y[k]))
  bg=tt[tt.model=='B_G'].iloc[0].to_dict()
  bg['source']='archive' if name=='clean' else 'post-lock fixed-weight supplement'
  wide=group.pivot(index=['fold','species'],columns='model',values=g.STAT).sort_index()
  assert np.array_equal(wide.index.get_level_values(0),np.repeat(np.arange(4),22))
  for key in g.STAT:
   z=(wide[key].Omega-wide[key].B_G).to_numpy()
   assert np.isfinite(z).all()
   lo,hi=np.quantile(g.weight(88,True)@z,[.025,.975])
   diffs.append(dict(track=track,unit=name,metric=key,delta=z.mean(),lo95=lo,hi95=hi,n_species=88,comparator='Omega minus B_G',bootstrap=10000,seed=2026))
   if key=='f1':bg.update(omega_minus_bg=z.mean(),lo95=lo,hi95=hi)
  summ.append(bg)
 assert max(checks)<1e-12
 g.save(v,'bg_replay_views',Q);g.save(refs,'bg_replay_peaks',Q)
 g.save(sp,'bg_replay_species',Q);g.save(summ,'bg_replay');g.save(diffs,'bg_replay_paired');g.save(a,'bg_replay_parity')
 receipt=dict(clean_spectra=len(a),clean_max_abs=float(a['max_abs'].max()),peak_set_changes=int(a.peaks_changed.sum()),
              assigned_pair_changes=int(a.matching_changed.sum()),clean_gallery_changes=int(a.retrieval_changed.sum()),
              scored_degraded=640,scored_stress=1760,scored_supplement=480,controls_checked=len(checks),controls_max_abs=float(max(checks)),
              source='side/bg_replay/SEAL.json',goal_reselected=False,primary_replaced=False)
 write(O/'evidence/bg_replay.json',receipt)
 print(receipt)
 print(pd.DataFrame(summ)[['unit','n_obs','f1','mfp','rmse','tp','fp','omega_minus_bg','lo95','hi95']].to_string(index=False))
if __name__=='__main__':score()

