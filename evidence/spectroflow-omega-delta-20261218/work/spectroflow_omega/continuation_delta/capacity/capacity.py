"""Anonymous training-menu certificates. No spectrum access, ID export or fitting.
Run python -B capacity.py from any directory, dependencies: Python >=3.10, NumPy.
"""
import csv
import json
from fractions import Fraction as Q
from math import lcm
from pathlib import Path
from typing import NamedTuple

import numpy as np

OUT = Path(__file__).resolve().parent
IN = OUT.parents[2]/'spectroflow_delta'
CONDITIONS = ('clean','mask10','mask25','snr20','snr10')
CLEAN, DEG, RAW = Q(1171,1000),Q(96,100),Q(550,640)
GOALS = dict(clean=Q(232,1000),degraded=Q(176,1000),mask25=Q(150,1000),
             snr10=Q(136,1000),net_tp=20)

class Cell(NamedTuple):
    f: Q
    t: int
    m: Q
    b: int

def total(rows):
    f,t,m,b = map(sum,zip(*rows))
    return Cell(f,t,m,b)

def lex(x):
    return x.f,x.t,-x.m,-x.b

def reprice(value, valid, lock):
    p,q,r,k = value.T
    a,b,s = (lock[t] for t in ('add','drop','swap'))
    cost = a+.045*(k>=2)+.025*(k>=3)-.026*(k==0)
    scores = np.column_stack([p*0,b-r,p-cost,p-r-s,p+q-2*cost-.04])
    idx = np.where(valid,scores,-np.inf).argmax(1)
    assert np.bincount(idx,minlength=5).tolist()==[lock['slot'+str(j)] for j in range(5)]
    return idx

def states(z, allowed, t, b, refs):
    # Fold the set of reachable count pairs, never store a backpointer or action list.
    pairs = {(0,0)}
    for i in z:
        opts = {(int(t[i,j]),int(b[i,j])) for j in np.flatnonzero(allowed[i])}
        pairs = {(a+x,y+d) for a,d in pairs for x,y in opts}
    n = int(refs[z].sum())
    return [Cell(Q(2*a,n+a+d) if n+a+d else Q(1),a,Q(d,len(z)),d) for a,d in pairs]

def cap_clean(cells):
    # Exact multiple-choice knapsack. State is the accumulated macro FP numerator.
    # No backtracking. Keep the best pair (F1 sum, TP) and the best TP separately.
    scale = lcm(*(v.m.denominator for options in cells for v in options))
    cap = int(len(cells)*CLEAN*scale)
    dp = {0:(Q(0),0,0,0)}
    for options in cells:
        nxt = {}
        for x in options:
            cost = int(x.m*scale)
            for k,(f,t,b,maxt) in dp.items():
                h = k+cost
                if h>cap:
                    continue
                rec = f+x.f,t+x.t,b-x.b,maxt+x.t
                if h in nxt:
                    prev = nxt[h]
                    rec = (*max(rec[:3],prev[:3]),max(rec[3],prev[3]))
                nxt[h] = rec
        dp = nxt
    assert dp
    k,(f,t,b,_) = max(dp.items(),key=lambda item:(item[1][:2],-item[0],item[1][2]))
    return Cell(f,t,Q(k,scale),-b),max(r[3] for r in dp.values())

def measure(totals, n):
    clean = totals[0]
    deg = total(totals[1:])
    result = {c:x.f/n for c,x in zip(CONDITIONS,totals)}
    result.update(degraded=deg.f/(4*n),clean_mfp=clean.m/n,deg_mfp=deg.m/(4*n),
                  clean_fp=clean.b,deg_fp=deg.b,clean_tp=clean.t,deg_tp=deg.t)
    return result

def certify(panel,lock):
    r = lock['recipe']
    with np.load(IN/f'cache/dp/f{panel}.npz',allow_pickle=False) as d:
        tp,fp,valid,value = [d[f'{r}_{k}'] for k in ('tp','fp','valid','value')]
        sp,c,refs,i = [d[k] for k in ('sp','c','nref','i')]
    species = np.unique(sp)
    n,ns = len(species),len(np.unique(i))
    assert (n,ns)==((88,160) if panel==4 else (66,120))
    assert len(sp)==ns*5==len(set(zip(i,c))) and set(c)==set(range(5))
    assert len(set(zip(i,sp,refs)))==ns
    assert valid.shape==(len(sp),5) and valid[:,0].all() and np.isfinite(value).all()
    assert np.all((tp>=0)&(tp<=refs[:,None])&(fp>=0))
    groups = [[np.flatnonzero((c==k)&(sp==s)) for s in species] for k in range(5)]
    chosen = reprice(value,valid,lock)
    hold = np.zeros_like(valid)
    hold[:,0] = True
    fixed = np.zeros_like(valid)
    fixed[np.arange(len(c)),chosen] = True
    assert np.all(valid[fixed])
    rows = []
    for mode,allowed in [('S',hold),('locked',fixed),('veto',fixed|hold),('full',valid)]:
        pool = [[states(z,allowed,tp,fp,refs) for z in group] for group in groups]
        uncon = [total([max(opts,key=lex) for opts in group]) for group in pool]
        # Independent TP bound from row maxima. Verify joint F1/TP optimality exactly.
        mx = np.where(allowed,tp,-1).max(axis=1)
        assert all(x.t==int(mx[c==k].sum()) for k,x in enumerate(uncon))
        specs = [(mode,uncon,uncon[0].t)]
        if mode in ('veto','full'):
            clean,maxt = cap_clean(pool[0])
            assert clean.f<=uncon[0].f and clean.t<=maxt<=uncon[0].t
            # Degraded: attaining every cell's independent maximum within both caps
            # proves its constrained maximum. Fail closed if this witness ever changes.
            deg = total(uncon[1:])
            assert deg.m<=DEG*4*n and deg.b<=RAW*4*ns
            specs.append((mode+'_cap',[clean]+uncon[1:],maxt))
        for label,totals,clean_tp_max in specs:
            m = measure(totals,n)
            if mode=='S':
                ref = m
            m.update(net_tp=m['deg_tp']-ref['deg_tp'])
            if mode=='locked':
                for name,old in [('clean','clean'),('degraded','degraded'),('mask25','mask25'),
                                 ('snr10','snr10'),('clean_mfp','clean_fp'),('deg_mfp','degraded_fp'),
                                 ('deg_fp','fp'),('deg_tp','tp')]:
                    assert abs(float(m[name])-lock[old])<1e-12
            bad = [k for k,v in GOALS.items() if m[k]<v]
            violation = [k for k,cap in [('clean_mfp',CLEAN),('deg_mfp',DEG),('deg_fp',RAW*4*ns)] if m[k]>cap]
            if label.endswith('_cap'):
                assert not violation
            rows.append(dict(panel=panel,recipe=r,ordinal=lock['ordinal'],species=n,specimens=ns,
                             policy=label,deg_fp_limit=int(4*ns*RAW),**m,
                             clean_tp_upper=clean_tp_max,deg_tp_upper=int(mx[c>0].sum()),
                             max_f1_and_max_tp_joint=clean_tp_max==m['clean_tp'],
                             three_caps=not violation,over_cap='|'.join(violation),
                             below_target='|'.join(bad),joint=not bad and not violation))
    by = {x['policy']:x for x in rows}
    # A veto action can only reject a selected edit. A menu switch can also replace it.
    locked,veto,oracle = [by[k] for k in ('locked','veto_cap','full_cap')]
    info = dict(panel=panel,recipe=r,species=n,specimens=ns,deg_fp_limit=int(4*ns*RAW))
    for k in ('clean','degraded','mask25','snr10','net_tp'):
        assert locked[k]<=veto[k]<=oracle[k]
        info.update({k+'_lock':locked[k],k+'_veto':veto[k],k+'_full':oracle[k],
                     k+'_withdraw_gain':veto[k]-locked[k],k+'_reselect_gain':oracle[k]-veto[k]})
    info.update(menu_joint=oracle['joint'],menu_shortfall=oracle['below_target'],
                veto_joint=veto['joint'],veto_shortfall=veto['below_target'])
    return rows,info

def save(name,records):
    with (OUT/name).open('w',encoding='utf8',newline='') as h:
        w = csv.DictWriter(h,fieldnames=list(records[0]))
        w.writeheader()
        for row in records:
            w.writerow({k:float(x) if isinstance(x,Q) else x for k,x in row.items()})

if __name__=='__main__':
    locks = json.loads((IN/'locks/GENERATOR.json').read_text(encoding='utf8'))['choices']
    assert len(locks)==5
    table,summary = [],[]
    for panel,entry in enumerate(locks):
        assert entry['Delta']['panel']==panel
        rows,info = certify(panel,entry['Delta'])
        table.extend(rows)
        summary.append(info)
        print('panel',panel,'menu_joint',info['menu_joint'],'miss',info['menu_shortfall'] or '-',
              'veto_joint',info['veto_joint'],'miss',info['veto_shortfall'] or '-')
    save('capacity.csv',table)
    save('gaps.csv',summary)
