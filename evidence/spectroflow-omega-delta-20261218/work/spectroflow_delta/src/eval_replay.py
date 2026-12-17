"""Independent, training-free replay of G1–4 from observation and reference rows.

No scorer import. Recompute all TP and gain/loss counts from the one-to-one
assignments, count unassigned peaks, reconstruct all 34 non-triage endpoints
and check the same source-table keys as the reports use. Does not tune.
"""
from pathlib import Path
import json, csv, math
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parents[1]
T=D/'tables';Q=D/'scores'

def load(stem,folder=Q):
    return pd.read_csv(folder/(stem+'.csv'),float_precision='round_trip',
      dtype={'observation_id':'string','i':'Int64','c':'Int64','fold':'string',
             'unmatched_cm':'string','unmatched_prediction_cm':'string','hits':'string'})

def parse(x):
    return [] if pd.isna(x) or not str(x) else list(map(int,str(x).split('|')))

def check_matches(tag):
    core=tag=='core'
    v=load('external_observations' if tag=='external' else tag+'_views').rename(columns={'method':'model'})
    p=load(tag+'_identities')
    keys=['observation_id'] if tag=='external' else ['fold','row']
    assert not v.duplicated(keys+['model']).any()
    assert not p.duplicated(keys+['reference_cm']).any()
    expected={'core':800,'stress':2240,'external':736}[tag]
    assert all(v.groupby('model').size()==expected)
    unpaired='unmatched_prediction_cm' if core else 'unmatched_cm'
    for k,m in v.groupby('model'):
        idx=p[k].notna()
        assert (abs(p.loc[idx,k]-p.loc[idx,'reference_cm'])<=8).all()
        assert not p[idx].duplicated(keys+[k]).any()
        miss=~p.S.notna()
        b=p.assign(n_ref=1,tp=idx,gain=idx&miss,loss=(~idx)&(~miss),retained=idx&(~miss))
        count=b.groupby(keys)[['n_ref','tp','gain','loss','retained']].sum()
        q=m.set_index(keys)
        np.testing.assert_array_equal(count.reindex(q.index,fill_value=0),q[count.columns])
        np.testing.assert_array_equal(m.fp,m[unpaired].map(parse).map(len))
        assert (m['empty']==(m.tp+m.fp==0)).all()
    return v,p

def sp(v,keys):
    by=v.groupby(['model','species',*keys])
    a=by[['tp','fp','n_ref']].sum()
    den=a.tp+a.fp+a.n_ref
    z=pd.DataFrame(index=a.index)
    z['f1']=np.where(den==0,1.,2*a.tp/den.clip(lower=1))
    z['mfp']=a.fp/by.size()
    z['empty']=by['empty'].mean()
    if 'misleading' in v:z['misleading']=by['misleading'].mean()
    return z.reset_index()

def macro(v,method='Delta',field='f1'):
    return float(v[v.model==method][field].mean())
def paired(v,k,field='f1'):
    return macro(v,field=field)-macro(v,k,field)

def internal(v,metrics):
    assert len(v[v.model=='Delta'])==800
    means=sp(v,['condition'])
    clean=means[means.condition=='clean']
    degraded=means[means.condition!='clean']
    assert len(degraded[degraded.model=='Delta'])==352 and len(clean[clean.model=='Delta'])==88
    for cond,panel in [('clean',clean),('deg',degraded)]:
        metrics[cond+'_f1']=macro(panel)
        metrics[cond+'_mfp']=macro(panel,field='mfp')
        for k in ('S','W','Simple'):metrics[cond+'_vs_'+k]=paired(panel,k)
    m=v[(v.model=='Delta')&(v.c>0)]
    metrics['deg_fp']=int(m.fp.sum())
    metrics['net_tp']=int(m.tp.sum()-v[(v.model=='S')&(v.c>0)].tp.sum())
    assert metrics['net_tp']==m.gain.sum()-m.loss.sum()
    for c in ('mask25','snr10'):metrics[c]=macro(degraded[degraded.condition==c])
    gallery=load('core_retrieval',T)
    sub=gallery[gallery.method=='Delta']
    assert len(sub)==72 and sub.species.nunique()==38
    metrics['top1']=sub.groupby('species').correct.mean().mean()

def stress(v,metrics):
    s=v[v.category!='diagnostic']
    assert len(s[s.model=='Delta'])==1760
    rates=sp(s,['category','unit','repeat'])
    for key in (['category','unit'],['category'],[]):
        rates=rates.groupby(['model','species',*key])[['f1','empty','misleading']].mean().reset_index()
    metrics['stress_f1']=macro(rates);metrics['stress_empty']=macro(rates,field='empty')
    metrics['stress_fp']=int(s[s.model=='Delta'].fp.sum())
    for k in ('S','W','R2'):metrics['stress_vs_'+k]=paired(rates,k)
    metrics['stress_mislead_vs_R2']=paired(rates,'R2','misleading')

def external(v,metrics):
    for n in (303,305):
        h=v if n==305 else v[~v.specimen_id.isin(['R250003','R250132'])]
        view=h[h.model=='Delta']
        assert len(view)==(736 if n==305 else 734)
        assert view.species.nunique()==n and view.specimen_id.nunique()==(394 if n==305 else 392)
        rates=sp(h,['wave']).groupby(['model','species']).f1.mean().reset_index()
        prefix='ext'+str(n)+'_'
        metrics[prefix+'f1']=macro(rates)
        metrics[prefix+'vs_S']=paired(rates,'S')
        metrics[prefix+'net_tp']=int(view.tp.sum()-h[h.model=='S'].tp.sum())
        assert view.groupby('specimen_id').changed.nunique().max()==1
        metrics[prefix+'edits']=int(view[view.changed==1].specimen_id.nunique())

def mechanism(p,metrics):
    d=p[p.c>0].copy()
    keys=['specimen_id','reference_cm']
    assert len(d)==4*794 and (d.groupby(keys).size()==4).all()
    hist=D.parent/'spectroflow_omega/continuation_delta/score_inputs/historical.csv'
    with hist.open(encoding='utf-8-sig',newline='') as f:
        known={(r['specimen'],int(r['nu'])) for r in csv.DictReader(f)}
    matches=d[d.Delta.notna()]
    assert len(known)==537 and known<=set(zip(d.specimen_id,d.reference_cm))
    metrics['hard537']=len(known&set(zip(matches.specimen_id,matches.reference_cm)))
    metrics['shift_release_unique']=int(len(matches[matches.NoShift.isna()].drop_duplicates(keys)))
    s=load('g3_shift_views')
    x=s[s.arm=='reg'].set_index(['fold','row']).sort_index()
    y=s[s.arm=='template'].set_index(['fold','row']).sort_index()
    assert len(x)==len(y)==640 and x.index.equals(y.index)
    assert (x.category==y.category).all()
    np.testing.assert_allclose(x.local_target,y.local_target,equal_nan=True)
    v=x.category=='unique'
    assert v.sum()>0 and x.local_target.notna().equals(v)
    metrics['shift_mae_diff']=(abs(x.mu[v]-x.local_target[v])-abs(y.mu[v]-y.local_target[v])).mean()
    metrics['shift_net_tp']=int(x.hits.map(parse).map(len).sum()-y.hits.map(parse).map(len).sum())

def records():
    result={}
    for stem in ('core','g24','g3'):
        a=load(stem+'_endpoints',T)
        for x in a.itertuples():
            assert x.metric not in result
            frame=load(Path(x.source).stem,T)
            loc=json.loads(x.row_key) if x.row_key.startswith('{') else {'row_key':x.row_key}
            for key,val in loc.items():frame=frame[frame[key]==val]
            assert len(frame)==1,(x.metric,x.source,loc)
            assert float(frame[x.column].iloc[0])==float(x.value),x.metric
            result[x.metric]=float(x.value)
    return result

def replay():
    assert (D/'locks/SEALED.json').is_file()
    m={}
    v,p=check_matches('core')
    internal(v,m)
    mechanism(p,m)
    stress(check_matches('stress')[0],m)
    external(check_matches('external')[0],m)
    expected=records()
    assert len(expected)==34 and set(expected)==set(m)
    rows=[]
    for k,old in expected.items():
        value=float(m[k])
        assert np.isfinite([old,value]).all() and abs(old-value)<1e-12,(k,old,value)
        rows.append(dict(metric=k,source_value=old,independent=value,error=value-old))
    err=max(abs(r['error']) for r in rows)
    report=dict(status='PASS',scope='G1–4, from observation, matching, shift and retrieval ledgers. No refit or arm selection.',
        measurements=len(rows),max_abs_error=err,exact=sum(r['error']==0 for r in rows),
        per_observation_assignments='Checked for all methods against every TP, unmatched peak count, gain, loss and retention.',
        source_locator_max_error=0,main_goals_checked_separately=True)
    print('G1–4 independent ledger replay',len(rows),err,flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    replay()
