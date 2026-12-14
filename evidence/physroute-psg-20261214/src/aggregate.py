"""Species-level formal comparisons from archived per-view peak counts.
No target file, learned policy or threshold is touched here. The main setting
is the FULL four-fold fp130 policy with near-budget calibration, even if all
incremental models fall back. Secondary settings are never used to decide.
"""
from pathlib import Path
import json,os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]; T=R/'tables'; K=R/'configs'
D=R.parent/'physroute-dapom-20261214/tables'
COND=['clean','mask10','mask25','snr20','snr10']
DEG='degraded_mean'
KEY=['point','budget','model','condition']
ITEM=['sample_id','species','fold','half']
COUNT=['tp','fp','fn','gained','lost','keep','outside','changed','edits',
       'added','added_hits','common_error_delta','total_error']
M=['macro_f1','actual_fp','rmse','recall','zero_rate','top1']
METHODS=['PSG','MLP','Det','PhysRoute','D','R1','R2','Swap0','Swap1','Swap2']
OLD=['B','B_G','Rule','Rule*','G7-simple','H7-simple']


def collect():
    a=pd.read_csv(T/'samples.csv')
    assert set(a.model)==set(METHODS)
    assert not a.duplicated(KEY+['sample_id']).any()
    expected=a[(a.model=='PhysRoute') & (a.budget=='near')]
    assert len(expected)==160*5*2 and expected.species.nunique()==88
    assert a.groupby(KEY).size().eq(160).all()
    cols=['point','condition']+ITEM
    assert (a.tp+a.fn).groupby([a[k] for k in cols]).nunique().max()==1
    assert (a.tp+a.fp==0).eq(a.zero).all()
    assert np.array_equal(expected.groupby('point').size().values,[800,800])
    # Retain only historical entries with identical split, view, version and denominator.
    old=T/'frozen_samples.csv'
    if not old.exists():
        b=pd.read_csv(D/'legacy/internal_samples.csv')
        c=pd.read_csv(D/'official_samples.csv')
        b=pd.concat([b[b.model.isin(OLD)],c[c.model.isin(OLD)]],ignore_index=True)
        b=b[['model']+cols+['tp','fp','fn','rmse','zero','top1']]
        b.to_csv(old,index=False)
    b=pd.read_csv(old)
    assert not b.duplicated(['model']+cols).any()
    merged=b.merge(expected[cols+['tp','fn']],on=cols,how='inner',suffixes=('','_base'),validate='many_to_one')
    assert len(merged)==len(b)
    assert ((merged.tp+merged.fn)==(merged.tp_base+merged.fn_base)).all()
    assert b.groupby(['point','model','condition']).size().eq(160).all()
    # B_G has clean only. Absent degradation cells remain NA, not imputed with B.
    b=pd.concat([b.assign(budget=v) for v in ['near','strict']],ignore_index=True)
    b['source']='frozen DAPOM and legacy'
    a['source']='PSG sealed'
    df=pd.concat([a,b],ignore_index=True)
    for k in COUNT+['zero','top1','rmse']:
        df[k]=pd.to_numeric(df[k],errors='raise').astype(float)
    assert np.isfinite(df[['tp','fp','fn','rmse']]).all().all()
    return df


def species(df):
    by=KEY+['fold','species']
    g=df.groupby(by,sort=True,dropna=False)
    z=g[COUNT].sum(min_count=1)
    z['n_specimens']=g.size()
    z['observations']=z['n_specimens']
    z['n_top1']=g.top1.count()
    z['n_top1_obs']=z['n_top1']
    z['no_peak']=g.zero.sum()
    z['rmse']=g.rmse.mean()
    z['top1']=g.top1.mean()
    z['zero_rate']=g.zero.mean()
    z['actual_fp']=z.fp/z.n_specimens
    den=2*z.tp+z.fp+z.fn
    z['macro_f1']=(2*z.tp/den).where(den>0,1.)
    z['recall']=z.tp/(z.tp+z.fn).replace(0,np.nan)
    z=z.reset_index()
    g=z[z.condition!='clean'].groupby([c for c in by if c!='condition'])
    assert g.size().eq(4).all()
    t=g[COUNT+['observations','no_peak','n_top1_obs']].sum(min_count=1)
    t[M]=g[M].mean()
    t[['n_specimens','n_top1']]=g[['n_specimens','n_top1']].first()
    t['condition']=DEG
    z=pd.concat([z,t.reset_index()],ignore_index=True)
    z['retention']=z.keep/(z.keep+z.lost).replace(0,np.nan)
    z['new_detection_precision']=z.added_hits/z.added.replace(0,np.nan)
    z['peak_mae_cm']=z.total_error/z.tp.replace(0,np.nan)
    z['common_mae_delta_cm']=z.common_error_delta/z.keep.replace(0,np.nan)
    z['pooled_zero_rate']=z.no_peak/z.observations
    return z.sort_values(by).reset_index(drop=True)


def summarize(z,fold=False):
    by=KEY+(['fold'] if fold else [])
    g=z.groupby(by)
    t=g[M].mean()
    t[COUNT+['n_specimens','observations','no_peak','n_top1','n_top1_obs']]=g[
        COUNT+['n_specimens','observations','no_peak','n_top1','n_top1_obs']].sum(min_count=1)
    t['n_species']=g.size()
    t['n_top1_species']=g.top1.count()
    t['n_recall_species']=g.recall.count()
    t['pooled_zero_rate']=t.no_peak/t.observations
    t['retention']=t.keep/(t.keep+t.lost).replace(0,np.nan)
    t['new_detection_precision']=t.added_hits/t.added.replace(0,np.nan)
    t['peak_mae_cm']=t.total_error/t.tp.replace(0,np.nan)
    t['common_mae_delta_cm']=t.common_error_delta/t.keep.replace(0,np.nan)
    t['coverage']=1.
    return t.reset_index()


def historical_na(t):
    # Do not silently carry forward a clean B_G comparison to perturbations.
    b=t[t.model=='B_G']
    if set(b.condition)=={'clean'}:
        blank=b[[x for x in t.columns if x in KEY+['fold']]].reindex(columns=t.columns)
        blank['source_note']='NA: no matched historical B_G perturbation'
        t=pd.concat([t]+[blank.assign(condition=c) for c in COND[1:]+[DEG]],ignore_index=True)
    return t


class Resampler:
    def __init__(self): self.cache={}
    def __call__(self,folds):
        key=tuple(folds)
        if key not in self.cache:
            rng=np.random.default_rng(2026)
            w=np.zeros((10000,len(key)),dtype=np.float64)
            for k in np.unique(folds):
                idx=np.flatnonzero(folds==k)
                ix=rng.choice(idx,(10000,len(idx)))
                for j in idx: w[:,j]=(ix==j).sum(1)
            self.cache[key]=w/len(key)
        return self.cache[key]


def paired(z):
    boot=Resampler()
    rows=[];effects=[];cols=M+['tp','fp','gained','lost','outside','changed']
    for (pt,bud),v in z.groupby(['point','budget']):
        order=['fold','species']
        values={m:{c:b.set_index(order).sort_index()[cols] for c,b in a.groupby('condition')}
                for m,a in v.groupby('model')}
        values['SwapMean']={c:sum(values[f'Swap{i}'][c] for i in range(3))/3 for c in COND+[DEG]}
        q=values['PSG']
        for ref,other in values.items():
            if ref=='PSG':continue
            pairs={c:q[c]-other[c] for c in other}
            omit={}
            if DEG in pairs:
                k=int(pairs[DEG].macro_f1.groupby(level='fold').mean().idxmax())
                best=max(COND[1:],key=lambda c:pairs[c].macro_f1.mean())
                pairs['without_best_fold']=pairs[DEG].drop(index=k,level='fold')
                # F1 and other macro metrics averaged over retained views; peak counts summed.
                left=[pairs[c] for c in COND[1:] if c!=best]
                few=sum(left)
                few[M]=few[M]/len(left)
                pairs['without_best_condition']=few
                omit=dict(without_best_fold=k,without_best_condition=best)
            for c,d in pairs.items():
                assert len(d)==(66 if c=='without_best_fold' else 88)
                if c in COND+[DEG]:
                    effects.append(d.reset_index().assign(point=pt,budget=bud,model='PSG',reference=ref,condition=c))
                groups={}
                for m in M:
                    f=d[m].notna().to_numpy()
                    if f.any():groups.setdefault(tuple(f),[]).append(m)
                for mask,metrics in groups.items():
                    subset=d.loc[list(mask)]
                    folds=subset.index.get_level_values('fold').to_numpy()
                    data=subset[metrics].to_numpy()
                    # Sampling unit: species with its full set of views and specimens.
                    samples=boot(folds)@data
                    low,high=np.quantile(samples,[.025,.975],axis=0)
                    for j,m in enumerate(metrics):
                        delta=data[:,j]
                        win=int((delta>1.e-12).sum())
                        lose=int((delta< -1.e-12).sum())
                        row=dict(point=pt,budget=bud,model='PSG',reference=ref,condition=c,metric=m,n=len(delta),
                                 delta=delta.mean(),lo=low[j],hi=high[j],positive=win,tie=len(delta)-win-lose,negative=lose,
                                 net_tp=subset.tp.sum(),net_fp=subset.fp.sum(),excluded=omit.get(c,''),
                                 n_tp_positive=int((subset.tp>1.e-12).sum()))
                        for k in range(4):
                            x=delta[folds==k]
                            row[f'fold{k}']=x.mean() if len(x) else np.nan
                            row[f'contribution{k}']=x.sum()/len(delta) if len(x) else np.nan
                        rows.append(row)
    pd.concat(effects,ignore_index=True).to_csv(T/'paired_species.csv',index=False)
    return pd.DataFrame(rows)


def verdict(t,p):
    t=t[(t.point=='fp130')&(t.budget=='near')].set_index(['model','condition'])
    p=p[(p.point=='fp130')&(p.budget=='near')&(p.metric=='macro_f1')&(p.condition==DEG)]
    e=p.set_index('reference').loc['PhysRoute']
    a=t.loc[('PhysRoute',DEG)]; q=t.loc[('PSG',DEG)]
    r=t.loc[('PhysRoute','clean')]; y=t.loc[('PSG','clean')]
    d=t.loc[('D','clean')]
    assert int(y.n_top1)==72 and int(y.n_top1_species)==38
    assert a.n_species==88 and a.n_specimens==160 and a.observations==640
    assert q.keep+q.lost==a.tp and q.keep+q.gained==q.tp and q.outside<=q.gained
    common=dict(clean_F1_vs_D=y.macro_f1-d.macro_f1,top1_vs_anchor=y.top1-r.top1,
                clean_RMSE_delta=y.rmse-r.rmse,degraded_RMSE_delta=q.rmse-a.rmse)
    protect=dict(clean_F1=common['clean_F1_vs_D']>=-.003,top1=common['top1_vs_anchor']>=-.015,
                 clean_RMSE=common['clean_RMSE_delta']<=.001,degraded_RMSE=common['degraded_RMSE_delta']<=.001)
    deg=dict(delta_f1=q.macro_f1-a.macro_f1,delta_fp=q.actual_fp-a.actual_fp,net_tp=q.tp-a.tp,net_fp=q.fp-a.fp,
             retention=q.retention,outside=q.outside,positive_species=e.positive,net_positive_species=e.n_tp_positive,
             delta_recall=q.recall-a.recall,delta_zero=q.zero_rate-a.zero_rate,changed_views=q.changed)
    diffs={model:q.macro_f1-t.loc[(model,DEG),'macro_f1'] for model in ('PhysRoute','R1','R2')}
    A=dict(**protect,degraded_F1=deg['delta_f1']>=.010,actual_fp=deg['delta_fp']<=.05,
           outside=q.outside>=10,net_tp=deg['net_tp']>=15,positive_species=e.positive>=8,retention=q.retention>=.95)
    B=dict(**protect,vs_strongest=min(diffs.values())>=-.003,actual_fp=deg['delta_fp']<=-.05,
           retention=q.retention>=.95,recall=deg['delta_recall']>=-.003,zero_rate=deg['delta_zero']<=.01)
    return dict(primary='fp130_near',A=all(A.values()),B=all(B.values()),checks_A=A,checks_B=B,
                selection='PSG' if all(A.values()) or all(B.values()) else 'PhysRoute',
                common=common,degraded=deg,F1_differences=diffs,
                bootstrap='10000 paired species samples stratified by fold; descriptive, seed 2026')


def swaps(df,p):
    """Compare to unpermuted PSG, NOT to the old anchor (not necessarily identical)."""
    combined=[]
    for i,point in enumerate(('fp130','fp100')):
        for f in range(4):
            with np.load(R/'sealed'/f'pub{f}_{i}.npz',allow_pickle=False) as a:
                c=np.asarray(COND)[a['c']]
                for budget in ['near','strict']:
                    canonical=a[f'PSG_{budget}_y']
                    for j in range(3):
                        changed=(canonical!=a[f'Swap{j}_{budget}_y']).any(1)
                        combined.append(pd.DataFrame(dict(point=point,budget=budget,reference=f'Swap{j}',
                            sample_id=a['ids'],condition=c,changed_vs_psg=changed.astype(int))))
    z=pd.concat(combined,ignore_index=True)
    keys=['point','budget','sample_id','condition']
    fields=['tp','fp','outside','gained','lost','hit_map']
    m=df[df.model=='PSG'][keys+fields]
    ref=df[df.model.str.startswith('Swap')][keys+fields+['model']].rename(columns={'model':'reference'})
    a=z.merge(m,on=keys,validate='many_to_one').merge(ref,on=keys+['reference'],
        suffixes=('','_ref'),validate='one_to_one')
    assert len(a)==9600
    def eval_pair(x,y):
        x,y=json.loads(x),json.loads(y)
        both=x.keys()&y.keys()
        return len(both),sum(abs(x[k]-int(k))-abs(y[k]-int(k)) for k in both)
    a['common'],a['sum_mae_delta']=zip(*(eval_pair(x,y) for x,y in zip(a.hit_map,a.hit_map_ref)))
    for col in fields[:-1]:a['delta_'+col]=a[col]-a[col+'_ref']
    a['observations']=1
    a=pd.concat([a,a[a.condition!='clean'].assign(condition=DEG)],ignore_index=True)
    stats=['point','budget','condition']
    tab=a.groupby(stats+['reference'])[['observations','changed_vs_psg','common','sum_mae_delta','outside','outside_ref',
        'delta_tp','delta_fp','delta_outside','delta_gained','delta_lost']].sum().reset_index()
    tab['common_mae_delta_cm']=tab.sum_mae_delta/tab.common.replace(0,np.nan)
    avg=tab.groupby(stats).mean(numeric_only=True).reset_index().assign(reference='SwapMean')
    dist=p[(p.metric=='macro_f1')&p.reference.str.startswith('Swap')]
    out=pd.concat([tab,avg],ignore_index=True).merge(dist[stats+['reference','delta','lo','hi','positive','tie','negative']],
        on=stats+['reference'],validate='one_to_one')
    out.to_csv(T/'permutations.csv',index=False)


def run():
    df=collect()
    z=species(df)
    z.to_csv(T/'species.csv',index=False)
    t=historical_na(summarize(z))
    t.to_csv(T/'summary.csv',index=False)
    historical_na(summarize(z,True)).to_csv(T/'folds.csv',index=False)
    p=paired(z)
    p.to_csv(T/'paired.csv',index=False)
    swaps(df,p)
    v=verdict(t,p)
    def scalar(x):return x.item()
    (K/'verdict.json').write_text(json.dumps(v,default=scalar,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(v,default=scalar,indent=2))

if __name__=='__main__':run()
