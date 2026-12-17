"""Independent reduction of the G1 evidence ledger with Python counters.
No scoring or modeling module is imported. The score entry separately redetects from spectra.
"""
import csv,json,math,os
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np

R=Path(__file__).resolve().parents[1];T=R/'tables';Q=R/'scores'
CONDS=('clean','mask10','mask25','snr20','snr10')
MEANS=('f1','macro_fp','top1','recall','rmse','empty','zero_hit','mislead')
TOTALS=('tp','fp','n_ref','views','queries','gain','loss','retained','changed_S','changed_detected','reassigned','d_fp')
BOOT=10000


def read(p):
    with p.open(encoding='utf8',newline='') as f:
        yield from csv.DictReader(f)


def parse(s):
    if s in ('','NA'):return []
    return list(map(int,s.split('|')))


def mean(values):
    a=[x for x in values if math.isfinite(x)]
    return fmean(a) if a else math.nan


def compare(a,b):
    a=float(a) if a!='NA' else math.nan
    b=float(b) if b!='NA' else math.nan
    if math.isnan(a) and math.isnan(b):return
    assert math.isclose(a,b,rel_tol=1.e-11,abs_tol=1.e-12),(a,b)


def aggregate(rows):
    tp,fp,n=[sum(r[k] for r in rows) for k in ['tp','fp','n_ref']]
    den=tp+fp+n
    return dict(f1=2*tp/den if den else 1.,macro_fp=fp/len(rows),recall=tp/n if n else math.nan,
        **{k:mean(r[k] for r in rows) for k in MEANS[2:] if k!='recall'},
        **{k:sum(r[k] for r in rows) for k in TOTALS})


def reduce_panel(sub):
    return {**{k:mean(r[k] for r in sub) for k in MEANS},
            **{k:sum(r[k] for r in sub) for k in TOTALS}}


def independent_weights(folds):
    rng=np.random.default_rng(2026)
    w=np.empty((BOOT,len(folds)))
    for f in sorted(set(folds)):
        positions=np.flatnonzero(folds==f);h=len(positions)
        ix=rng.integers(h,size=(BOOT,h))
        flat=(np.arange(BOOT)[:,None]*h+ix).ravel()
        w[:,positions]=np.bincount(flat,minlength=BOOT*h).reshape(BOOT,h)
    return w


def run():
    rows=defaultdict(list);seen=set();anchor={};retrieval=Counter();n=0
    for r in read(Q/'core_views.csv'):
        m,c,f,s,i=r['method'],r['condition'],int(r['fold']),r['species'],int(r['i'])
        assert (m,i,c) not in seen;seen.add((m,i,c))
        tp,fp,ref=(int(r[k]) for k in ('tp','fp','n_ref'))
        real=parse(r['reference_cm']);good=parse(r['matched_reference_cm']);pred=parse(r['matched_prediction_cm'])
        bad=parse(r['unmatched_prediction_cm'])
        assert len(set(real))==ref and len(set(good))==len(pred)==tp and len(bad)==fp
        assert len(set(pred+bad))==tp+fp and set(good)<=set(real)
        assert all(abs(a-b)<=8 for a,b in zip(good,pred))
        new,lost=set(parse(r['new_reference_cm'])),set(parse(r['lost_reference_cm']))
        before=(set(good)-new)|lost
        assert set(good)-before==new and before-set(good)==lost
        assert len(new)==int(r['gain']) and len(lost)==int(r['loss']) and len(before)==int(r['matched_S'])
        key=i,c
        old=(frozenset(before),fp-int(r['d_fp']),tuple(real))
        assert anchor.setdefault(key,old)==old
        assert len(before&set(good))==int(r['retained'])
        assert (tp==0)==bool(int(r['zero_hit'])) and (tp+fp==0)==bool(int(r['empty']))
        assert (tp==0 and fp>0)==bool(int(r['mislead']))
        top=float(r['top1']) if r['top1']!='NA' else math.nan
        a={k:int(r[k]) for k in TOTALS if k not in ('views','queries')}
        a.update(views=1,queries=int(math.isfinite(top)),top1=top,rmse=float(r['rmse']),
            empty=int(tp+fp==0),zero_hit=int(tp==0),mislead=int(tp==0 and fp>0))
        rows[m,c,f,s].append(a)
        n+=1
    assert len(anchor)==800
    cells=defaultdict(dict)
    for (m,c,f,s),rr in rows.items():cells[m,c][f,s]=aggregate(rr)
    methods=set(k[0] for k in cells)
    for m in methods-{'B_G'}:
        for f,s in cells[m,'clean']:
            cells[m,'degraded'][f,s]=reduce_panel([cells[m,c][f,s] for c in CONDS[1:]])
    assert len(cells)==len(methods)*6-5
    checked=0
    for r in read(T/'core.csv'):
        model=r['method'];cond=r['condition'];part=cells[model,cond]
        assert len(part)==int(r['species'])==88
        u=reduce_panel(list(part.values()))
        assert u['n_ref']==(3176 if cond=='degraded' else 794)
        assert u['queries']==(72 if cond=='clean' else 0)
        for k,x in u.items():compare(r[k],x);checked+=1
    ids=sorted(cells['Omega','clean'])
    ff=np.array([f for f,s in ids])
    assert np.array_equal(ff,np.repeat(np.arange(4),22))
    w=independent_weights(ff)
    paired=0;intervals=0
    for r in read(T/'core_paired.csv'):
        k,c,b=r['metric'],r['condition'],r['comparator']
        u=np.array([cells['Omega',c][key][k]-cells[b,c][key][k] for key in ids])
        ok=np.isfinite(u)
        count=k in ('tp','fp')
        fn=sum if count else fmean
        compare(r['delta'],fn(u[ok]))
        for f in range(4):
            compare(r['fold'+str(f)],fn(u[ok&(ff==f)]))
            compare(r['omit_fold'+str(f)],fn(u[ok&(ff!=f)]))
        paired+=1
        if (c in ['degraded','clean'] and k in ['f1','macro_fp','fp','top1'] and b in ['S','Simple','W','R2','Repair','Wbudget']):
            draw=w[:,ok]@u[ok]
            if not count:draw/=w[:,ok].sum(1)
            lo,hi=np.percentile(draw,[2.5,97.5])
            compare(r['lo95'],lo);compare(r['hi95'],hi)
            intervals+=1
    for r in read(T/'core_retrieval.csv'):
        retrieval[r['event']]+=1
    assert sum(retrieval.values())==72
    stable=0
    for r in read(Q/'core_stability.csv'):
        a,b=map(parse,[r['peak_cm_before'],r['peak_cm_after']])
        assert len(a)==int(r['peaks_before']) and len(b)==int(r['peaks_after'])
        assert (a==b)==bool(int(r['exact_same']))
        i=j=matches=0
        # Greedy sorted matching counts the maximum cardinality for one-dimensional equal-radius intervals.
        while i<len(a) and j<len(b):
            if a[i]+8<b[j]:i+=1
            elif b[j]+8<a[i]:j+=1
            else:i+=1;j+=1;matches+=1
        assert matches==int(r['paired_8'])
        stable+=1
    assert stable==2400
    part=defaultdict(Counter)
    columns=('tp','fp','n_ref','gain','loss','retained','net_tp','d_fp','safe_gain','safe_fp_reduction_only','same_as_Omega')
    for r in read(Q/'core_routes.csv'):
        data={k:int(r[k]) for k in columns}
        assert data['net_tp']==data['gain']-data['loss']
        assert bool(data['safe_gain'])==(int(r['supported'])==1 and data['gain']>0 and data['loss']==0 and data['d_fp']<=0)
        assert bool(data['safe_fp_reduction_only'])==(r['action']=='T' and data['gain']==data['loss']==0 and data['d_fp']<0)
        for c in [r['condition']]+(['degraded'] if r['condition']!='clean' else []):
            for action in ('all',r['action']):part[c,r['method'],action].update(dict(data,selected=1))
    route_count=0
    for row in read(T/'core_routes.csv'):
        sample=part[row['condition'],row['method'],row['action']]
        for col in (*columns,'selected'):
            compare(row[col],sample[col])
        if row['action']=='all':
            rates=reduce_panel(list(cells[row['method'],row['condition']].values()))
            for col in ('tp','fp','n_ref','gain','loss','retained','d_fp'):
                compare(sample[col],rates[col])
        route_count+=1
    audit=dict(result='PASS',source='scores/core_views.csv and core_stability.csv',methods=len(methods),
        view_method_records=n,main_table_values=checked,species_contrasts=paired,independent_paired_intervals=intervals,
        bootstrap_draws=BOOT,seed=2026,clean_retrieval_events=dict(retrieval),short_perturbation_comparisons=stable,
        route_comparisons=route_count,
        scope='Independent aggregate and ledger check. Use omega_core.py score for full spectral redetection.')
    (Q/'core_check.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print(json.dumps(audit),flush=True)


if __name__=='__main__':run()
