"""Article source tables. No fitting, threshold search or score calls."""
from pathlib import Path
import pandas as pd,numpy as np,json
R=Path(__file__).resolve().parents[1];T=Path(globals().get('OUT_TABLES',R/'tables'));L=R.parent/'physroute-dapom-20261214/tables'
def rd(s):return pd.read_csv(T/(s+'.csv'),low_memory=False)
def write(name,**panels):
 a=pd.concat([v.assign(panel=k) for k,v in panels.items()],ignore_index=True)
 a.to_csv(T/(name+'.csv'),index=False)
s=rd('summary');p=rd('paired');t=rd('timing2')
primary=s[s.point.eq('fp130')];cmp=p[p.point.eq('fp130')]
clean=primary[primary.condition.eq('clean')].copy()
for m,clock in [('PSG','PSG_end_ms'),('PhysRoute','base_ms'),('MLP','MLP_end_ms'),('B','B_ms')]:
 row=t[t.clock.eq(clock)].iloc[0]
 for c in ['p50_ms','p95_ms','params_total','params_extra']:clean.loc[clean.model==m,'cpu_'+c]=row[c]
legacy=pd.read_csv(L/'legacy/native_cost.csv')
legacy['model']=legacy.arm.map({'B':'B','D':'D','r':'Rule','neural':'PhysRoute'})
write('Table1_clean',clean=clean,cpu_enabled_panel=t,original_gpu=legacy.dropna(subset=['model']))
write('Table2_degraded',scores=primary[primary.condition!='clean'],comparisons=cmp[cmp.condition!='clean'],fold=rd('folds').query('point=="fp130" and condition!="clean"'))
write('SI_fp100',scores=s[s.point=='fp100'],comparisons=p[p.point=='fp100'])
a=rd('peak_changes').query('condition!="clean" and point=="fp130" and model=="PSG" and budget=="near"').copy()
a['stratum']=np.where(a.history.eq(0),'never537','reachable257')
rows=[]
for st,g in a.groupby('stratum'):
 for reason in ['all','gained','lost','keep','outside','no_edge','reachable_not_generated','generated_not_detected','generated_unmatched','veto','merged','reassigned','direct','weak','shift','joint']:
  j=g if reason=='all' else g[g[reason]==1] if reason in g else g[(g.miss_reason==reason)|(g.category==reason)]
  rows.append(dict(stratum=st,reason=reason,events=len(j),distinct_peaks=len(j.drop_duplicates(['sample_id','segment','index'])),species=j.species.nunique(),specimens=j.sample_id.nunique()))
grp=pd.DataFrame(rows);grp.to_csv(T/'peak_strata.csv',index=False)
x=pd.read_csv(R.parent/'physroute-former-20261213/tables/cross_effects.csv');s0=rd('samples').query('point=="fp130" and model=="PSG" and budget=="near" and condition!="clean"')
sp=s0.groupby(['fold','species'])[['gained','lost','keep','outside','d_tp','d_fp','edits','changed']].sum().reset_index()
sp.to_csv(T/'peak_species.csv',index=False)
write('Table3_mechanism',original_interaction=x[x.point.eq('fp130')&x.effect.eq('interaction')],precheck=rd('precheck'),reach=rd('precheck_sources'),validation_only=rd('validation_edits'),official=primary.query('model in ["PSG","MLP","Det","PhysRoute"]'),strata=grp,permutation=rd('permutations'),funnel=rd('release_counts'),morphology=rd('shape_summary').query('point=="fp130" and budget=="near" and model=="PSG"'))
ext=pd.read_csv(L/'Table4_transfer.csv');fix=pd.read_csv(L/'SI_transfer305.csv')
def retrospective(x):
 return x.loc[(x.model.isin(['PhysRoute','Rule','R1','R2','B']))&((x.panel=='performance')|((x.panel=='risk')&(x.ranking=='distance')&(x.section.isin(['threshold','coverage']))))].copy().rename(columns={'panel':'source_panel'}).assign(version='Original only - retrospective')
write('Table4_coverage',internal=primary[primary.model.isin(['PSG','PhysRoute','MLP','Det'])],timing=t,original303=retrospective(ext),original305=retrospective(fix),PSG_external=pd.DataFrame([dict(model='PSG',version='Not evaluated: internal gate failed')]))
print(grp.query('events>0').to_string(index=False))
