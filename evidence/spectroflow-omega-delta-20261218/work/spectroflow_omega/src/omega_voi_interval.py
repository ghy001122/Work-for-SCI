"""Independent G5 paired total-FP interval check without the supplied queue code.
Counts are linear, so exact cutoff-tie probabilities suffice for total false positives.
This calculation is deliberately not used for nonlinear F1.
"""
import os,csv,json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
R=Path(__file__).resolve().parents[1]
Q=R/'scores';T=R/'tables'


def read(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))


def interval():
    data=read(Q/'voi_views.csv')
    table=read(T/'voi.csv')
    n=10000
    rng=np.random.default_rng(2026)
    pairs=sorted(set((r['fold'],r['species']) for r in data))
    groups={g:i for i,g in enumerate(pairs)}
    assert len(groups)==88
    fold=np.array([int(g[0]) for g in pairs])
    mult=np.ones((n+1,len(groups)),np.int32)
    for f in range(4):
        ix=np.flatnonzero(fold==f)
        assert len(ix)==22
        mult[1:,ix]=rng.multinomial(22,np.full(22,1/22),size=n)
    estimates={};highest=0.
    for mode in ['global','within_fold']:
        dif={pct:np.zeros(n+1) for pct in (10,25,50)}
        for c in ('mask10','mask25','snr20','snr10'):
            for f in (['all'] if mode=='global' else list(range(4))):
                z=[r for r in data if r['condition']==c and (f=='all' or int(r['fold'])==f)]
                z.sort(key=lambda r:-float(r['triage']))
                score=np.array([float(r['triage']) for r in z])
                delta=np.array([int(r['restored_fp'])-int(r['initial_fp']) for r in z],np.int32)
                idx=np.array([groups[r['fold'],r['species']] for r in z])
                start=np.r_[0,np.flatnonzero(np.diff(score)!=0)+1]
                # Identical copies and all distinct specimens at a tied rank share one inclusion probability.
                for lo in range(0,n+1,768):
                    block=slice(lo,min(n+1,lo+768))
                    m=mult[block][:,idx]
                    count=np.add.reduceat(m,start,axis=1)
                    effect=np.add.reduceat(m*delta,start,axis=1)
                    prior=np.cumsum(count,axis=1)-count
                    size=count.sum(1)
                    for pct,vec in dif.items():
                        quota=np.maximum(1,(size*pct+50)//100)
                        mass=np.minimum(count,np.maximum(0,quota[:,None]-prior))
                        prob=np.divide(mass,count,out=np.zeros_like(mass,dtype=float),where=count>0)
                        vec[block]+=np.sum(effect*prob,axis=1)-effect.sum(1)*quota/size
        for pct,draw in dif.items():
            observed,*limits=[draw[0],*np.percentile(draw[1:],[2.5,97.5])]
            row,=[r for r in table if r['method']=='triage' and r['mode']==mode and int(r['budget_pct'])==pct and r['condition']=='four']
            orig=np.array([float(row['delta_total_fp'+k]) for k in ('','_lo','_hi')])
            highest=max(highest,float(np.max(abs(orig-[observed,*limits]))))
            estimates[mode+'_'+str(pct)]=dict(delta=float(observed),lo95=float(limits[0]),hi95=float(limits[1]))
    assert highest<1.e-8
    out=dict(passed=True,draws=n,seed=2026,scope='Paired total FP intervals, triage vs random only',
        formula='Sum within-rank count increments weighted by exact inclusion probabilities after each resample.',
        comparisons=6,max_abs_error=highest,estimates=estimates)
    (Q/'voi_interval_check.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print('G5 independent count interval check',highest,estimates['global_25'],flush=True)


if __name__=='__main__':interval()
