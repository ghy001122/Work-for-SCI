"""Identify the donor path of every recovery. No alteration of sealed actions."""
from delta_inputs import *
import pandas as pd
from frozen_geometry import spans,segment_indices
def run():
 assert (L/'SEALED.json').is_file()
 rows=[];trace=[]
 views=pd.read_csv(D/'scores/core_identities.csv')
 flags=pd.read_csv(D/'scores/g3_identities.csv').set_index(['specimen_id','nu'])
 for f in range(4):
  n=role(fold(f),f,'strict')
  d=data(n);a=read(C/'obs'/(n+'.npz'));p=read(P/'core'/f'f{f}.npz')
  fit=d['fit'];m=read(SRC,'ir im')
  x=sim(d['x'],d['m'],m['ir'][fit],m['im'][fit])@np.array([.32,.53,.15])
  y,mask,_,cap=getbank(fit)
  ledger=np.zeros_like(y)
  for u in range(len(fit)):
   for l,r in spans(mask[u]):
    pk=segment_indices(y[u,l:r].astype(float),.10)[0]+l
    ledger[u,pk]=y[u,pk]
  for z in views[(views.fold==f)&(views.Delta.isna()!=views.S.isna())].itertuples():
   j=z.row;gain=pd.notna(z.Delta);v=int(z.Delta if gain else z.S);rank=np.argsort(-x[j],kind='stable')
   _,sel=np.unique(SP[fit[rank]],return_index=True);idx=rank[np.sort(sel)][:12]
   weights=np.exp(16*(x[j,idx]-x[j,idx[0]]));weights/=weights.sum()
   new=set(ph.peak_indices(p['y'][j]))-set(ph.peak_indices(a['S'][j]))
   if gain:
    assert (v-180)//2 in new
    # Determine the actual emitted component. When two lines are present the first is fixed.
    added=set(ph.peak_indices(p['fixed1'][j]))-set(ph.peak_indices(a['S'][j]))
    column=1 if p['action'][j]==4 and (v-180)//2 not in added else 0
   else:column=2
   k=int(p['candidate_indices'][j,column]);assert k>=0
   mu=a['mu'][j,k];shape=a['features'][j,k];kind='parent' if not gain else 'cluster' if shape[30]>0 else 'smoothed_IR'
   if not gain:assert v==AX[a['grid'][j,k]]
   source=[]
   if kind=='cluster':
    hit=np.flatnonzero(d['valid'][j,0]&(abs(d['nu'][j,0]-mu)<.001))
    assert len(hit)==1
    family=hit[0]
    for u in np.flatnonzero(d['input_member_ok'][j,family]):
     i=d['donor'][j,u];assert i in fit
     source.append((i,float(d['input_members'][j,family,u,0]),np.nan))
   elif kind=='smoothed_IR':
    for q,u in enumerate(idx):
     for l in np.flatnonzero((ledger[u]>0)&(abs(AX-mu)<=12)):
      source.append((fit[u],AX[l],weights[q]*ledger[u,l]*np.exp(-.5*((AX[l]-mu)/3.1)**2)))
    assert len(source)
   assert all(META['fold'][u]!=f and META['species'][u]!=z.species for u,_,_ in source)
   flag=flags.loc[z.specimen_id,z.reference_cm]
   key=dict(fold=f,row=j,species=z.species,specimen=z.specimen_id,condition=z.condition,ref_cm=z.reference_cm,detected_cm=v)
   for u,center,wt in source:trace.append(dict(**key,source=kind,library_specimen=META['ids'][u],library_species=META['species'][u],donor_cm=center,relative_weight=wt))
   rows.append(dict(**key,event='gain' if gain else 'loss',action=int(p['action'][j]),candidate=k,source=kind,mu=mu,width=a['width'][j,k],
     score=p['score'][j,k],rule_score=p['simple_score'][j,k],donors=len(set(i for i,_,_ in source)),historical=flag.historical,current=flag.current,
     no_shift_hit=int(pd.notna(z.NoShift)),rule_hit=int(pd.notna(z.Rule)),simple_hit=int(pd.notna(z.Simple)),same_track_novel=int(gain and flag.current and z.c>0)))
 r=pd.DataFrame(rows);r.to_csv(D/'scores/peak_paths.csv',index=False)
 pd.DataFrame(trace).to_csv(D/'scores/donor_paths.csv',index=False)
 r['scope']=np.where(r.condition=='clean','clean','degraded')
 out=r.groupby(['scope','event','source']).agg(views=('row','size'),species=('species','nunique'),rule_did_not_match=('rule_hit',lambda z:int((1-z).sum())),also_no_shift=('no_shift_hit','sum'),additional=('same_track_novel','sum')).reset_index()
 out.to_csv(D/'tables/peak_paths.csv',index=False)
 r.query('same_track_novel==1').to_csv(D/'tables/expert_misses.csv',index=False)
 assert len(r)==117 and r.same_track_novel.sum()==7
 print(out.to_string(index=False))
 print(r[r.same_track_novel==1][['species','specimen','ref_cm','detected_cm','source','donors','condition','rule_hit']].to_string(index=False))
 anchors=pd.read_csv(D/'scores/candidate_anchors.csv')
 output=[]
 for name,v in [('clean',anchors[anchors.c==0]),('degraded',anchors[anchors.c>0]),('mask10',anchors[anchors.c==1]),('mask25',anchors[anchors.c==2]),('snr20',anchors[anchors.c==3]),('snr10',anchors[anchors.c==4])]:
  for removed,g in v.groupby('removed'):
   output.append(dict(scope=name,removed=removed,count=len(g),mean_score=g.score.mean(),actual_match=g.assigned.mean(),matches=g.assigned.sum(),species=g.species.nunique()))
 pd.DataFrame(output).to_csv(D/'tables/deletion_risk.csv',index=False)
if __name__=='__main__':run()
