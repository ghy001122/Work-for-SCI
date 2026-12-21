"""Precommitted within-fold allocation. Neither the CPU probe nor failed results stop the study."""
from __future__ import annotations
import numpy as np
import pandas as pd

N_BOOT=10000
SEED=2026
from study import BASE as RECIPES, FOUR, FIVE, ALL, ROUND, choose
LOWER=.95
ARMS=('IDPlus','S','W','R2','Simple')
CORE=('clean_f1','deg_f1','mask25','snr10','top1','clean_mfp','deg_mfp','deg_fp','net_tp')
TARGETS=np.array([.232,.176,.150,.136,.515,1.171,.960,550/160,20/160])
SIGNS=np.array([1,1,1,1,1,-1,-1,-1,1])
PAIR=tuple(f'{c}_vs_{a}' for a in ARMS[1:] for c in ('clean','deg'))
NAMES=CORE+PAIR

def design():
    return dict(protocol='IDplus-4',reps=N_BOOT,seed=SEED,level=LOWER,
                thresholds=dict(zip(CORE,TARGETS.tolist())),contrasts=list(PAIR),
                stages=[list(RECIPES),list(FOUR),list(FIVE)],mandatory=3,maximum=5,
                decision_unit='within_outer_fold',performance_stop=False)

def _groups(frame):
    d=frame.loc[frame.arm.isin(ARMS)].copy()
    if len(d)!=3000 or d.duplicated(['sid','arm','c']).any():
        raise ValueError('five aligned arms from the 3000-row validation file required')
    if set(d.c)!=set(range(5)) or d.groupby('sid').sp.nunique().max()!=1:
        raise ValueError('bad conditions or specimen map')
    if d.groupby('sp').block.nunique().max()!=1 or d.groupby('sid').n.nunique().max()!=1:
        raise ValueError('cross-block species or changing reference')
    d['top']=pd.to_numeric(d.top.replace('',np.nan))
    sp=d[['sp','block']].drop_duplicates().sort_values(['block','sp'])
    if len(sp)!=66 or not sp.groupby('block').size().eq(22).all():raise ValueError('need three blocks of 22')
    out={}
    for name in ARMS:
        v=d[d.arm==name]
        if len(v)!=600 or len(v.sid.unique())!=120:raise ValueError('invalid arm')
        g=v.groupby(['sp','c'])
        e=g[['tp','fp','n']].sum()
        f=(2*e.tp/(e.n+e.tp+e.fp)).fillna(1.)
        def array(x):return x.unstack().loc[sp.sp,range(5)].to_numpy(float)
        f=array(f)
        top=array(g.top.mean())[:,0]
        m=array(g.fp.mean())
        out[name]=np.column_stack([f[:,0],f[:,1:].mean(1),f[:,2],f[:,4],top,
                m[:,0],m[:,1:].mean(1),array(e.fp)[:,1:].sum(1),array(e.tp)[:,1:].sum(1),
                array(g.size())[:,0]])
    v=out['IDPlus']
    if not np.isfinite(v[:,4]).any() or not all(np.array_equal(np.isfinite(a[:,4]),np.isfinite(v[:,4])) for a in out.values()):
        raise ValueError('unaligned retrieval species')
    return out,sp.block.to_numpy()

def _values(g,w):
    a=g['IDPlus']
    # 'deg_fp' and 'net_tp' are rates per specimen over FOUR degraded views together.
    def div(num,den):return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
    n=w.sum(1)
    den=w@a[:,9]
    x=(w@np.nan_to_num(a[:,:9]))/n[:,None]
    x[:,4]=div(w@np.nan_to_num(a[:,4]),w@np.isfinite(a[:,4]).astype(float))
    x[:,7]=div(w@a[:,7],den)
    x[:,8]=div(w@(a[:,8]-g['S'][:,8]),den)
    return np.column_stack([x]+[(w@(a[:,:2]-g[b][:,:2]))/n[:,None] for b in ARMS[1:]])

def _margin(x):
    m=x.copy()
    m[:,:9]=(m[:,:9]-TARGETS)*SIGNS
    return m

def summarize(frame):
    g,blk=_groups(frame)
    rng=np.random.default_rng(SEED)
    weights=np.zeros((N_BOOT,len(blk)))
    names=sorted(set(blk))
    block=np.stack([(blk==q).astype(float) for q in names])
    for q in names:
        ids=np.flatnonzero(blk==q)
        draws=rng.integers(0,len(ids),size=(N_BOOT,len(ids)))
        np.add.at(weights,(np.arange(N_BOOT)[:,None],ids[draws]),1.)
    val=_values(g,np.ones((1,len(blk))))[0]
    by=_values(g,block)
    z=_values(g,weights)
    # One-sided simultaneous lower limits on eight paired differences.
    # Same units and same resample for all. This is a training allocation
    # heuristic conditional on frozen predictions, never a confirmatory test.
    err=np.max(z[:,9:]-val[None,9:],axis=1)
    bound=max(0.,float(np.quantile(err,LOWER,method='higher')))
    rows={}
    for j,k in enumerate(NAMES):
        valid=np.isfinite(z[:,j])
        if not np.isfinite(val[j]) or not np.isfinite(by[:,j]).all() or not valid.any():
            raise ValueError('one or more blocks have no evaluable denominator')
        rows[k]=dict(point=float(val[j]),blocks=dict(zip(names,by[:,j].tolist())),
                     interval95=np.quantile(z[valid,j],[.025,.975]).tolist(),
                     joint_lower=float(val[j]-bound) if j>=9 else None,valid_draws=int(valid.sum()))
    # Count endpoints have been converted to rates as in the V3 budget.
    return dict(endpoints=rows,simultaneous_cost=bound,
          nine_point=bool((_margin(val[None])[0,:9]>=0).all()),
          paired_point=bool((val[9:]>0).all()),eight_lower_positive=bool((val[9:]>bound).all()))

def joint_win(p):
    return p['nine_point'] and p['eight_lower_positive'] and not p['all_keep']

def allocation(profiles):
    '''Select exactly one next training run using this outer fold only.
    Prior run order is verified by qualification.trace on every resume.
    '''
    if len(profiles)<3:return dict(next=RECIPES[len(profiles)],reason='mandatory')
    ranked=[dict(v['row'],joint_win=joint_win(v)) for v in profiles.values()]
    best=choose(ranked);k=best['recipe']
    out=dict(winner=k,joint_win=joint_win(profiles[k]))
    if out['joint_win'] or len(profiles)==5:
        return dict(out,next=None,reason='joint_win' if out['joint_win'] else 'budget_exhausted')
    if len(profiles)==3:
        # Relative clean vs degradation deficits. Any FP violation takes priority.
        c=max(0.,1-best['clean_f1']/.232,
              *(-best['clean_vs_'+a]/.232 for a in ARMS[1:]))
        d=max(0.,1-best['deg_f1']/.176,1-best['snr10']/.136,
              1-best['mask25']/.150,1-best['top1']/.515,
              *(-best['deg_vs_'+a]/.176 for a in ARMS[1:]))
        overspend=best['clean_mfp']>1.171 or best['deg_mfp']>.96 or best['deg_fp']>412
        use_sup=overspend or c>=d
        return dict(out,next=FOUR[0] if use_sup else FOUR[1],reason='fp_or_clean' if use_sup else 'noise_or_retrieval',
                    gaps=[float(c),float(d)],budget_violation=bool(overspend))
    if len(profiles)!=4:raise ValueError('unregistered trial count')
    # Select the repair based on actual paired release under a fixed action.
    z=profiles[k]['shift']
    use_shift=((z.get('released_adds',0)>0 and z['detected_changed']==0) or z['tp']<0 or z['gained_identities']<z['lost_identities'] or
               (z['detected_changed']>0 and z['tp']==0 and z['gained_identities']==0))
    return dict(out,next=FIVE[0] if use_shift else FIVE[1],
                reason='shift_damage_or_futile_movement' if use_shift else 'identity_and_first_choice',shift=z)
