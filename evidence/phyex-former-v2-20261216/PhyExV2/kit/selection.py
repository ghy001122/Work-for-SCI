"""只在 inner 与 pubcal 上选择工作点，不接收 pub。详见 selection_接口.md。"""
import numpy as np
import pandas as pd

COND = ('clean','mask10','mask25','snr20','snr10')
KINDS = ('base','first','top')
STAT = ('tp','fp','new3','edit')
FIELDS = [f'{k}_{s}' for k in KINDS for s in STAT]


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _validate(data, role, n):
    _check(isinstance(data, pd.DataFrame) and data.columns.is_unique, 'expected a dataframe')
    _check('role' in data and len(data) and data.role.notna().all() and data.role.eq(role).all(),
           'wrong role or empty data')
    columns = ['species','sample','condition','truth','valid','score', *FIELDS]
    _check(set(columns).issubset(data), 'required fields missing')
    d = data[columns].reset_index(drop=True).copy()
    _check(not d.isna().any().any(), 'missing values')
    _check(set(d.condition)==set(COND) and d.species.nunique()==n, 'wrong species or conditions')
    _check(not d.duplicated(['sample','condition']).any(), 'duplicate view')
    groups = d.groupby('sample', observed=True)
    _check(groups.size().eq(5).all() and groups.species.nunique().eq(1).all()
           and groups.truth.nunique().eq(1).all(), 'incomplete specimen or inconsistent identity')
    for c in ['truth','score','valid',*FIELDS]:
        _check(pd.api.types.is_numeric_dtype(d[c]), 'numeric column required: '+c)
        a = d[c].to_numpy(float)
        _check(np.isfinite(a).all(), 'nonfinite values: '+c)
        if c=='score':
            continue
        _check((a>=0).all() and (a==np.floor(a)).all(), 'invalid count: '+c)
        if c=='valid' or c.endswith('_edit'):
            _check((a<=1).all(), 'invalid flag: '+c)
        d[c] = a.astype(np.int64)
    for k in KINDS:
        _check((d[k+'_tp']<=d.truth).all() and (d[k+'_new3']<=d[k+'_tp']).all(),
               'impossible TP or outside-three count')
    _check(not d.base_edit.any() and not d.base_new3.any(), 'base must be unedited expert')
    _check(not (d.first_edit & d.valid).any(), 'cannot change a locked repair')
    _check((d.top_edit == (d.first_edit | d.valid)).all(), 'inconsistent top edit flag')
    for s in STAT:
        for left,right,test in [('base','first',d.first_edit==0),('first','top',d.valid==0)]:
            _check((d.loc[test,left+'_'+s] == d.loc[test,right+'_'+s]).all(),
                   'inconsistent unmodified statistics')
    return d


def balanced_halves(data, seed=2026):
    """只用物种、标本、固定随机流。返回 species -> 0/1，供同折所有方法共用。"""
    _check('role' in data and data.role.notna().all() and data.role.eq('inner').all(),
           'balanced_halves accepts inner only')
    pairs = data[['species','sample']].drop_duplicates()
    _check(not pairs.isna().any().any() and pairs['sample'].is_unique, 'invalid identities')
    counts = pairs.groupby('species',observed=True)['sample'].size().sort_index()
    _check(len(counts)==22, 'expected 22 species')
    ix = np.random.default_rng(seed).permutation(len(counts))
    result, size, count = {}, [0,0], [0,0]
    for i in sorted(ix, key=lambda x:-counts.iloc[x]):
        side=min((v for v in (0,1) if count[v]<11),key=lambda v:(size[v],count[v],v))
        result[counts.index[i]]=side
        size[side]+=int(counts.iloc[i])
        count[side]+=1
    return result


def _values(d):
    return {k:d[[k+'_'+s for s in STAT]].to_numpy(np.int64) for k in KINDS}


def _metric_fn(d, base, budget):
    _check(budget in ('near','strict'), 'unknown budget')
    sp = pd.factorize(d.species, sort=True)[0]
    c = pd.Categorical(d.condition, categories=COND).codes.astype(int)
    cell = sp*5+c
    n = np.bincount(cell)
    y = np.bincount(cell, weights=d.truth)
    deg = c!=0
    _check((n>0).all(), 'empty species-condition group')
    def measure(v):
        tp,fp = [np.bincount(cell,weights=v[:,i]) for i in (0,1)]
        denom=tp+fp+y
        f1=np.divide(2*tp,denom,out=np.ones_like(tp),where=denom!=0).reshape(-1,5)
        return dict(clean_f1=float(f1[:,0].mean()), deg_f1=float(f1[:,1:].mean()),
                    deg_fp=float((fp/n).reshape(-1,5)[:,1:].mean()),
                    outside3=int(v[deg,2].sum()), net_tp=int((v[deg,0]-base[deg,0]).sum()),
                    edits=int(v[:,3].sum()))
    origin = measure(base)
    def evaluate(v):
        m=measure(v)
        m['feasible'] = (m['clean_f1'] >= origin['clean_f1']-.003-1e-12
                         and m['deg_fp'] <= origin['deg_fp']+(.05 if budget=='near' else 0)+1e-12)
        return m
    return evaluate


def _fit(d, budget):
    a=_values(d)
    evaluate=_metric_fn(d,a['base'],budget)
    score=d.score.to_numpy(float)
    valid=d.valid.to_numpy(bool)
    best=dict(mode='base',tau=float('inf'),**evaluate(a['base']))
    def order(m):
        return (m['deg_f1'],m['outside3'],m['net_tp'],-m['deg_fp'],-m['edits'],m['tau'])
    for tau in np.r_[np.inf,np.unique(score[valid])[::-1]]:
        v=np.where((valid & (score>=tau))[:,None],a['top'],a['first'])
        current=dict(mode='cascade',tau=float(tau),**evaluate(v))
        if current['feasible'] and order(current)>order(best):
            best=current
    return best


def decisions(scores, valid, point):
    """仅需预测信息。返回每视图 base/first/top，调用方据此选择真实数值谱。"""
    scores=np.asarray(scores,float)
    flags=np.asarray(valid)
    _check(scores.shape==flags.shape and np.isfinite(scores).all()
           and np.isin(flags,[0,1]).all(), 'invalid prediction input')
    if point['mode']=='base':
        return np.full(scores.shape,'base')
    _check(point['mode']=='cascade' and (np.isfinite(point['tau']) or point['tau']==np.inf),
           'invalid calibration point')
    return np.where(flags.astype(bool)&(scores>=point['tau']), 'top', 'first')


def inner_crossfit(data, budget='near', halves=None):
    """单个检查点的内选。points 按应用侧编号，pooled 用两个未参与该侧定阈的半折合并计数。"""
    d=_validate(data,'inner',22)
    if halves is None:
        halves=balanced_halves(data)
    side=d.species.map(halves)
    _check(set(halves)==set(d.species) and side.isin([0,1]).all() and
           all(d.loc[side==j,'species'].nunique()==11 for j in (0,1)), 'invalid inner halves')
    a=_values(d)
    outputs=a['base'].copy()
    points={}
    for j in (0,1):
        use=side.eq(j).to_numpy()
        point=_fit(d.loc[~use],budget)
        points[j]=dict(point,cal_half=1-j,apply_half=j)
        choice=decisions(d.score.to_numpy(),d.valid.to_numpy(),point)
        for key in KINDS:
            idx=use & (choice==key)
            outputs[idx]=a[key][idx]
    pooled=_metric_fn(d,a['base'],budget)(outputs)
    return dict(points=points,pooled=pooled,base=_metric_fn(d,a['base'],budget)(a['base']),feasible=pooled['feasible'],budget=budget)


def calibrate_opposite(data, apply_half, budget='near'):
    """仅接受本折法定对侧的 11 种 pubcal 流。返回的成绩仅是标定成绩。"""
    _check(apply_half in (0,1), 'invalid application half')
    d=_validate(data,'pubcal',11)
    _check('half' in data and data.half.notna().all() and data.half.eq(1-apply_half).all(),
           'pubcal must contain exactly the opposite half')
    return dict(_fit(d,budget),cal_half=1-int(apply_half),apply_half=int(apply_half),budget=budget)


def select_checkpoint(results):
    """For one fold only. Input maps (seed,learning_rate,epoch) to near inner_crossfit results.
    Inputs must include all 16 configurations. A base-only escape remains possible.
    Report ties before the deterministic seed and learning-rate ordering.
    """
    plan={(seed,lr,epoch) for seed in (2026,2027) for lr in (.001,.0005) for epoch in (2,4,6,8)}
    _check(set(results)==plan, 'require all inner comparisons for this fold')
    _check(all(r['budget']=='near' for r in results.values()), 'near points only')
    def order(item):
        key,result=item
        seed,lr,epoch=key
        m=result['pooled']
        return (m['deg_f1'],m['outside3'],m['net_tp'],-m['deg_fp'],-m['edits'],-epoch,-seed,-lr)
    feasible=[(k,v) for k,v in results.items() if v['feasible']]
    if not feasible:return dict(mode='base',reason='no feasible checkpoint')
    k,r=max(feasible,key=order)
    # Compare with original anchor on the same crossed inner views.
    if 'base' not in r:raise ValueError('missing original reference')
    if order((k,{'pooled':r['base']}))>=order((k,r)):
        return dict(mode='base',reason='no improvement over frozen route')
    use=any(m['mode']=='cascade' and np.isfinite(m['tau']) for m in r['points'].values())
    if not use:return dict(mode='first_only',reason='only fixed repairs selected in both directions')
    return dict(mode='refit',seed=int(k[0]),lr=float(k[1]),epochs=int(k[2]))
