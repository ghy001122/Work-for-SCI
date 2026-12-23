"""Deterministic 3+2 nested search. Never evaluate an outer target here."""
import json,math
from pathlib import Path
from collections import Counter
import numpy as np
from redetect import target,score
CFG=json.loads(Path(__file__).with_name('recipes.json').read_text(encoding='utf8'))
ORDER=[r['id'] for r in CFG['rounds']]
POLICY=CFG['search']
REQUIRED=POLICY['required']
CONTROLS=POLICY['controls']
if ORDER != REQUIRED+[POLICY[k] for k in ('clean_branch','degraded_branch','final_branch')] or POLICY['max_rounds']!=5:
    raise ValueError("inconsistent preregistration")
def recipe(name):
    d=CFG['base']
    r=next(r for r in CFG['rounds'] if r['id']==name)['overrides']
    return {**d,**r,'loss_weights':{**d['loss_weights'],**r.get('loss_weights',{})},'id':name}
def validate_labels(d,pred):
    rows=[]
    g=(d['c']==0)&~d['gallery_query'].astype(bool)
    ix=np.flatnonzero(g);ix=ix[np.argsort(d['species'][ix])]
    if len(ix)!=22 or len(set(d['species'][ix]))!=22:raise ValueError('inner pseudo-gallery')
    mask=d['ym'][ix].astype(bool).all(0);gal=d['y'][ix][:,mask].astype(float)
    if not mask.any():raise ValueError('gallery support')
    gal/=np.maximum(np.linalg.norm(gal,axis=1,keepdims=True),1.e-12)
    for i,x in enumerate(pred):
        r,h,fp=score(x,target(d['y'][i],d['ym'][i].astype(bool)));sp=d['species'][i]
        top=np.nan
        if d['c'][i]==0 and d['gallery_query'][i]:
            top=int(np.linalg.norm(x[mask])>0 and d['species'][ix[np.argmax(gal@x[mask])]]==sp)
        rows.append(dict(id=d['ids'][i],species=sp,c=d['c'][i],tp=len(h),fp=len(fp),n=len(r),top=top,
                         hit=tuple(h.keys())))
    return rows
def summarize(rows):
    import pandas as pd
    z=pd.DataFrame(rows)
    if len(z)!=600 or z.species.nunique()!=66 or z.id.nunique()!=120 or z.duplicated(['id','c']).any() or not z.groupby('id').c.apply(lambda s:set(s)==set(range(5))).all():
        raise ValueError('need 3 x 22 species, 120 specimens and five conditions')
    by=z.groupby(['species','c']);t=by[['tp','fp','n']].sum()
    F=(2*t.tp/t.sum(axis=1)).fillna(1).groupby(level=1).mean()
    mfp=by.fp.mean().groupby(level=1).mean()
    d=z[z.c!=0]
    return dict(clean=float(F[0]),deg=float(F[1:].mean()),m25=float(F[2]),n10=float(F[4]),other=float(F[1:4].mean()),
                top1=float(by.top.mean().mean()),cfp=float(mfp[0]),dfp=float(mfp[1:].mean()),total=int(d.fp.sum()),
                U=len({(a.id,v) for a in d.itertuples() for v in a.hit}),TP=int(d.tp.sum()))
def gaps(m,controls):
    """Max relative shortfall on each side. Exact equality fails strict comparisons."""
    if not all(math.isfinite(v) for v in m.values()):raise ValueError('invalid metrics')
    if set(controls)-set(CONTROLS):raise ValueError('unknown comparator')
    c,d,n=CFG['limits']
    x=dict(cfp=m['cfp']/c-1,dfp=m['dfp']/d-1,total=m['total']/math.floor(n*480/640)-1)
    excess=max(0.,*x.values())
    f=POLICY['floors']
    x.update({k:1.-m[k]/target for k,target in f.items()})
    for name,control in controls.items():
        for k in (('clean','deg','top1') if name=='L' else ('clean','deg')):
            v=control[k]
            if not math.isfinite(v) or not 0<=v<=1:raise ValueError('invalid inner comparator')
            if m[k]<=v:
                x[k]=max(x[k],(v-m[k])/max(f[k],v),1.e-12)
    missing=[k for k in CONTROLS if k not in controls]
    cl=max(0.,x['cfp'],x['clean'],x['top1'])
    de=max(0.,x['dfp'],x['total'],x['deg'],x['m25'],x['n10'])
    return dict(excess=excess,clean_gap=cl,degraded_gap=de,missing=missing,
                all_met=not missing and max(cl,de)==0,shortfalls={k:v for k,v in x.items() if v>0})
def utility(m):
    return (.32*m['deg']/.186+.16*m['clean']/.236+.12*m['top1']/.515+.12*m['m25']/.150+
            .10*m['other']/.19+.07*m['n10']/.18+.11*m['U']/(185*.75))
def rank(metrics,name,controls=None):
    r=gaps(metrics,controls or {})
    return (int(r['excess']==0),-r['excess'],int(r['all_met']),utility(metrics),
            metrics['deg'],metrics['top1'],-ORDER.index(name))
def best(results,controls):
    return max(results,key=lambda a:rank(results[a],a,controls))
def _decision(prefix,controls):
    if len(prefix)<len(REQUIRED):return REQUIRED[len(prefix)]
    if len(prefix)>=POLICY['max_rounds']:return None
    g=gaps(prefix[best(prefix,controls)],controls)
    if g['all_met']:return None
    if len(prefix)==len(REQUIRED):
        return POLICY['clean_branch' if g['clean_gap']>=g['degraded_gap'] else 'degraded_branch']
    return POLICY['final_branch']
def next_round(results,controls):
    # Re-evaluate the admissible prefix even when a saved run is resumed.
    prefix={}
    for code,m in results.items():
        if _decision(prefix,controls)!=code:raise ValueError('out-of-policy search sequence')
        prefix[code]=m
    return _decision(prefix,controls)
def lock(q,results,controls):
    if q not in range(4) or next_round(results,controls) is not None:
        raise ValueError('finish all required and triggered rounds')
    winner=best(results,controls)
    decisions=[];prefix={}
    for code,m in results.items():
        prefix[code]=m
        if len(prefix)<3:continue
        lead=best(prefix,controls)
        decisions.append(dict(after=code,leader=lead,next=_decision(prefix,controls),
                              **gaps(results[lead],controls)))
    return dict(outer=q,recipe=winner,inner=results,controls=controls,decisions=decisions,
                budget_feasible=bool(rank(results[winner],winner,controls)[0]))
def deployment(locks):
    if len(locks)!=4 or {r['outer'] for r in locks}!=set(range(4)):raise ValueError('four fold locks required')
    for rec in locks:
        if lock(rec['outer'],rec['inner'],rec['controls'])!=rec:raise ValueError('inconsistent lock')
    votes=Counter(x['recipe'] for x in locks)
    # A conditional recipe need not have run in every fold. Never impute losses or rerun it.
    def key(code):
        won=[utility(r['inner'][code]) for r in locks if r['recipe']==code]
        return votes[code],math.fsum(won)/len(won),-ORDER.index(code)
    return max(votes,key=key)
