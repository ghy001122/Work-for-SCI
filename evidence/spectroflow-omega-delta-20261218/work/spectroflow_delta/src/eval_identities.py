"""Decompose per-view TP changes into broader coverage and repeated matches."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from eval_delta import D,T,Q,save,table,core

def run():
    assert (D/'locks/SEALED.json').is_file()
    v=table('g3_reference_views',Q);v['S']=v['S']>0;v['Delta']=v['Delta']>0
    u=v.groupby(['fold','species','specimen_id','nu'])[['S','Delta']].sum().astype(int).reset_index()
    u['scope']=np.where(u.S>0,np.where(u.Delta>0,'both','only_S'),np.where(u.Delta>0,'only_Delta','neither'))
    u['exposure_change']=u.Delta-u.S
    u['coverage_change']=(u.Delta>0).astype(int)-(u.S>0).astype(int)
    u['repeat_change']=u.exposure_change-u.coverage_change
    assert len(u)==794
    h=table('core');h=h[h.condition=='degraded'].set_index('method')
    for k in ['S','Delta']:assert u[k].sum()==h.loc[k,'tp']
    save(u,'g3_repeat_identity',Q)
    cnt=pd.crosstab(u.S,u.Delta).reindex(index=range(5),columns=range(5),fill_value=0)
    save(cnt.rename(columns=lambda x:'Delta_'+str(x)).reset_index(),'g3_repeat_matrix')
    tab=[]
    meta=table('degraded_species')[['fold','species']].sort_values(['fold','species']).set_index(['fold','species'])
    boot=core.draws(meta.index.get_level_values('fold').to_numpy())
    for scope,a in [('all',u),*list(u.groupby('scope'))]:
        d=a.groupby(['fold','species'])[['exposure_change','coverage_change','repeat_change']].sum().reindex(meta.index,fill_value=0)
        row=dict(scope=scope,identities=len(a),species=a.species.nunique(),S_views=a.S.sum(),Delta_views=a.Delta.sum(),
                 S_unique=int((a.S>0).sum()),Delta_unique=int((a.Delta>0).sum()))
        for k in d:
            row[k]=d[k].sum()
            low,hi=np.quantile(boot@d[k].to_numpy(),[.025,.975])
            row[k+'_lo95']=low;row[k+'_hi95']=hi
        assert row['exposure_change']==row['coverage_change']+row['repeat_change']
        tab.append(row)
    save(tab,'g3_coverage_vs_repeat')
    print(pd.DataFrame(tab).to_string(index=False))
if __name__=='__main__':run()
