"""Species-balanced formal summaries from post-seal view and identity ledgers."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
T=Path(os.environ['PHYEX_REPLAY_TABLES'])
PSG=ROOT.parent/'physroute-psg-20261214'
sys.path[:0]=[str(PSG/'src'),str(ROOT/'PhyExV2/ops')]
from aggregate import Resampler
from grade import grade
COND=['clean','mask10','mask25','snr20','snr10']
DEG='degraded_mean'
POINT=['point','budget']
KEY=POINT+['model','condition']
VKEY=KEY+['fold','sample_id']
METRICS=['macro_f1','actual_fp','rmse','recall','zero_rate','top1']
COUNT=['tp','fp','fn','keep','lost','gained','outside','changed','edits',
       'lost_vs_L','gained_vs_L','changed_vs_L','net_tp','net_fp','zero','empty','misleading','no_hit']
PRIMARY="point=='fp130' and budget=='near'"

def save(df,name):
    f=T/(name+'.csv')
    temp=f.with_suffix('.tmp')
    df.to_csv(temp,index=False)
    os.replace(temp,f)
    return df

def savejson(o,name):
    f=T/(name+'.json')
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(o,allow_nan=False,indent=2,default=lambda v:v.item())+'\n',encoding='utf8')
    os.replace(tmp,f)

def collect(a):
    assert not a.duplicated(VKEY).any()
    assert a.groupby(KEY).size().eq(160).all()
    assert a.groupby(KEY).species.nunique().eq(88).all()
    assert a.groupby(KEY).top1.count().eq(72).all()
    assert (a.zero==(a.tp+a.fp==0)).all()
    assert ((a.tp+a.fn).groupby([a[x] for x in ['sample_id']]).nunique()==1).all()
    b=pd.read_csv(PSG/'tables/frozen_samples.csv',float_precision='round_trip')
    # Align species, specimen, observed view, half, point and truth counts before reuse.
    k=['point','sample_id','species','fold','half','condition']
    x=a.loc[(a.model=='R')&(a.budget=='near'),k+['tp','fn']]
    c=b.merge(x,on=k,validate='many_to_one',suffixes=['','_R'])
    assert len(c)==len(b) and not b.duplicated(['model']+k).any()
    assert ((c.tp+c.fn)==(c.tp_R+c.fn_R)).all()
    assert b.groupby(['point','model','condition']).size().eq(160).all()
    b=b.assign(no_hit=b.tp.eq(0),misleading=b.tp.eq(0)&b.fp.gt(0),source='legacy/frozen_samples')
    a=a.assign(source='v2/sealed')
    out=pd.concat([x[['source']+VKEY+['species','half','top1','rmse']+[c for c in COUNT if c in x]]
                   for x in [a,b.assign(budget='near'),b.assign(budget='strict')]],ignore_index=True)
    out[COUNT]=out[COUNT].astype(float)
    return out

def species(df):
    g=df.groupby(KEY+['fold','species'])
    s=g[COUNT].sum(min_count=1)
    s['n_specimens']=s['observations']=g.size()
    s['n_top1']=g.top1.count()
    s['rmse']=g.rmse.mean()
    s['top1']=g.top1.mean()
    s['zero_rate']=s.zero/s.observations
    s['actual_fp']=s.fp/s.observations
    den=2*s.tp+s.fp+s.fn
    s['macro_f1']=(2*s.tp/den).where(den>0,1.)
    s['recall']=s.tp/(s.tp+s.fn).replace(0,np.nan)
    s['source']=g.source.first()
    s['half']=g.half.first()
    s=s.reset_index()
    g=s[s.condition!='clean'].groupby(POINT+['model','fold','species'])
    assert g.size().eq(4).all()
    x=g[COUNT+['observations']].sum(min_count=1)
    x[METRICS]=g[METRICS].mean()
    x[['n_specimens','n_top1','source','half']]=g[['n_specimens','n_top1','source','half']].first()
    out=pd.concat([s,x.reset_index().assign(condition=DEG)],ignore_index=True)
    out['retention']=out.keep/(out.keep+out.lost).replace(0,np.nan)
    return out

def overall(s,byfold=False,byhalf=False):
    k=KEY+(['fold'] if byfold else [])+(['half'] if byhalf else [])
    g=s.groupby(k)
    z=g[METRICS].mean()
    c=COUNT+['n_specimens','observations','n_top1']
    z[c]=g[c].sum(min_count=1)
    z['source']=g.source.first()
    z['n_species']=g.size()
    z['n_top1_species']=g.top1.count()
    z['n_recall_species']=g.recall.count()
    z['retention']=z.keep/(z.keep+z.lost).replace(0,np.nan)
    z['pooled_zero_rate']=z.zero/z.observations
    z=z.reset_index()
    b=z[z.model=='B_G']
    if set(b.condition)=={'clean'}:
        missing=[b[k].assign(condition=c,source='NA: B_G clean only') for c in COND[1:]+[DEG]]
        z=pd.concat([z]+missing,ignore_index=True)
    return z

def paired(s):
    boot=Resampler()
    rows=[]; effects=[]
    for (pt,bd),v in s.groupby(POINT):
        data={m:{c:y.set_index(['fold','species']).sort_index()[METRICS+['tp','fp']]
                 for c,y in x.groupby('condition')} for m,x in v.groupby('model')}
        contrasts=[('F',k) for k in data if k!='F' and not k.startswith(('Joint','Swap'))]
        contrasts+=[('P','R'),('L','P'),('L','R')]
        contrasts+=[(f'Joint{i}',f'Swap{i}') for i in range(3)]
        for arm,ref in contrasts:
            delta={c:data[arm][c]-y for c,y in data[ref].items()}
            drop={}
            if DEG in delta:
                best=delta[DEG].macro_f1.idxmax()
                delta['without_best_species']=delta[DEG].drop(index=best)
                drop['without_best_species']=best[1]
                sub=sum(delta[c] for c in COND[2:])
                sub[METRICS]=sub[METRICS]/3
                delta['without_mask10']=sub
                drop['without_mask10']='mask10'
            for cond,x in delta.items():
                assert len(x)==(87 if cond=='without_best_species' else 88)
                if cond in (DEG,'clean'):
                    effects.append(x.reset_index().assign(point=pt,budget=bd,model=arm,reference=ref,condition=cond))
                groups={}
                for m in METRICS:
                    mask=x[m].notna()
                    if mask.any():groups.setdefault(tuple(mask),[]).append(m)
                for use,metrics in groups.items():
                    a=x.loc[list(use)]
                    folds=a.index.get_level_values(0).to_numpy()
                    vals=a[metrics].to_numpy()
                    lo,hi=np.quantile(boot(folds)@vals,[.025,.975],axis=0)
                    for j,m in enumerate(metrics):
                        d=vals[:,j]
                        pos=int((d>1e-12).sum());neg=int((d< -1e-12).sum())
                        row=dict(point=pt,budget=bd,model=arm,reference=ref,condition=cond,metric=m,
                                 delta=d.mean(),lo=lo[j],hi=hi[j],positive=pos,tie=len(d)-pos-neg,
                                 negative=neg,n=len(d),net_tp=a.tp.sum(),net_fp=a.fp.sum(),excluded=drop.get(cond,''))
                        for f in range(4):
                            part=d[folds==f]
                            row[f'fold{f}']=part.mean() if len(part) else np.nan
                        rows.append(row)
    save(pd.concat(effects,ignore_index=True),'paired_species')
    return pd.DataFrame(rows)

def decision(t,p):
    x=t.query(PRIMARY).set_index(['model','condition'])
    row=p.query(PRIMARY+" and model=='F' and reference=='R' and metric=='macro_f1' and condition=='degraded_mean'").iloc[0]
    q=json.loads((ROOT/'PhyExV2/ops/primary_template.json').read_text('utf8'))
    q['positive_species']=int(row.positive)
    for k in q['counts']:
        q['counts'][k]=int(x.loc[('F','clean' if k.startswith('n_top1') else DEG),k])
    for section,condition in [('degraded',DEG),('clean','clean')]:
        for method,v in q[section].items():
            for k in v:
                scalar=x.loc[(method,condition),k]
                v[k]=int(scalar) if k in COUNT else float(scalar)
    savejson(q,'full_precision')
    verdict=grade(q)
    savejson(verdict,'verdict')
    print(json.dumps(verdict,indent=2),flush=True)
    return verdict

def decompose(t):
    rows=[]
    metrics=METRICS+['tp','fp','fn','gained','lost','keep','outside','changed','edits']
    for key,g in t.groupby(POINT+['condition']):
        x=g.set_index('model')[metrics]
        path=[('F','R'),('P','R'),('L','P'),('F','L'),('F','P'),('F','Vote'),('F','Prior')]
        assert np.allclose(x.loc['F']-x.loc['R'],sum(x.loc[a]-x.loc[b] for a,b in path[1:4]),rtol=0,atol=1.e-12,equal_nan=True)
        for a,b in path:
            rows.append(dict(point=key[0],budget=key[1],condition=key[2],contrast=a+'-'+b,**(x.loc[a]-x.loc[b]).to_dict()))
    save(pd.DataFrame(rows),'decomposition')

def review(queues,views,paired):
    q=queues.merge(views[VKEY+['tp','fp','zero','misleading','no_hit']],on=VKEY,how='left',validate='one_to_one')
    assert not q.tp.isna().any()
    save(q,'review_views')
    rows=[]
    for (pt,bd,model),block in q.groupby(POINT+['model']):
        for dim in [[],['fold'],['condition'],['fold','condition']]:
            for key,g in (block.groupby(dim) if dim else [((),block)]):
                args=dict(zip(dim,key if isinstance(key,tuple) else (key,)))
                for target in ['misleading','no_hit','zero']:
                    evt=g[target].to_numpy(float)
                    hit=evt@g.p_review
                    random=evt@g.p_random
                    pool=evt@g.eligible
                    slots=round(g.p_review.sum())
                    rows.append(dict(point=pt,budget=bd,model=model,fold=args.get('fold','all'),condition=args.get('condition',DEG),
                         event=target,views=len(g),eligible=int(g.eligible.sum()),full_empty=int((~g.eligible).sum()),
                         coverage=g.eligible.mean(),review_slots=slots,events_total=evt.sum(),events_pool=pool,
                         expected_captured=hit,random_same_pool=random,extra_captured=hit-random,
                         yield_review=hit/slots if slots else np.nan,yield_random=random/slots if slots else np.nan,
                         remaining_pool=pool-hit,remaining_all=evt.sum()-hit))
    r=pd.DataFrame(rows)
    # Pair the review summary with species-balanced F−R sensitivity by condition.
    s=paired.query("model=='F' and reference=='R' and metric=='macro_f1' and condition!='clean'")
    s=s[POINT+['condition','delta','lo','hi','positive','negative','tie','excluded']].assign(fold='all',event='misleading',model='F')
    return r.merge(s,on=POINT+['condition','fold','model','event'],how='outer',validate='one_to_one')
