"""Pre-committed train-only recipe selection and provenance guards."""
from itertools import combinations
from collections import Counter
import numpy as np
from pathlib import Path
import json

OUTER='0123'
def train_roles(t):
    if not t or ''.join(sorted(set(t)))!=t or not set(t)<=set(OUTER):raise ValueError('fold code')
    return ([f't{t}_half{h}' for h in (0,1)] if len(t)==1 else
            [f't{t.replace(q,"")}_q{q}'+('_oof' if len(t)==4 else '') for q in t])

def plan(q):
    q=str(q)
    if q not in list(OUTER):raise ValueError('outer fold')
    t=OUTER.replace(q,'')
    cal=str((int(q)+1)%4);u=t.replace(cal,'')
    return dict(outer=q,allowed=t,train_only=[n for r in range(1,4) for s in combinations(t,r) for n in train_roles(''.join(s))],
                inner=[dict(fit=t.replace(k,''),valid=k,role=f't{t.replace(k,"")}_q{k}') for k in t],
                after_lock=[f't{t}_q{q}_strict',f't{t}_q{q}_stress'],
                fixed_uq=dict(fit=u,cal=f't{u}_q{cal}',test=f't{u}_q{q}_strict'))

def level(row):
    """Use ONLY inner predictions pooled over the three 22-species validation folds.
    Feasible first, then worst goal deficit, worst controlled F1 advantage, then ties.
    """
    if row.get('scope')!='inner_oof' or row['outer'] not in range(4):raise ValueError('inner only')
    if row['n_degraded']!=480 or row['n_species']!=66:raise ValueError('incomplete inner panel')
    req={'clean_mfp':1.171,'deg_mfp':.960,'deg_fp':550*480/640}
    goals={'clean_f1':.232,'top1':.515,'deg_f1':.176,'mask25':.150,'snr10':.136,'net_tp':20*480/640}
    refs=[f'{z}_vs_{a}' for z in ('clean','deg') for a in ('S','W','R2','Simple')]
    if not np.isfinite([row[k] for k in [*req,*goals,*refs]]).all():raise ValueError('missing score')
    miss=[max(0.,row[k]/v-1) for k,v in req.items()]
    deficit=[max(0.,1-row[k]/v) for k,v in goals.items()]
    if row['deg_fp']!=int(row['deg_fp']) or row['net_tp']!=int(row['net_tp']):
        raise ValueError('FP and TP counts must be integral')
    if any(row[k]<0 for k in req) or any(not 0<=row[k]<=1 for k in goals if k!='net_tp'):
        raise ValueError('impossible training score')
    adv=min(row[k] for k in refs)
    return (any(miss),sum(miss),adv<=0,max(deficit),sum(deficit),-adv,
            -(.35*row['clean_f1']+.65*row['deg_f1']),str(row['recipe']))

BASE=('A1','A2','A3')
FOUR=('A4_SUP','A4_NOISE')
FIVE=('A5_SHIFT','A5_UNION')
ALL=BASE+FOUR+FIVE
ROUND={k:int(k[1]) for k in ALL}

def choose(rows):
    rows=list(rows)
    if not rows or len({r['outer'] for r in rows})!=1:raise ValueError('outer roles may not mix')
    if len(rows)>5 or any(ROUND.get(r['recipe'])!=r['round'] for r in rows):
        raise ValueError('invalid V4 trial')
    if len({r['round'] for r in rows})!=len(rows):raise ValueError('one variant per round')
    return min(rows,key=lambda r:(not r.get('joint_win',False),*level(r)))

def vote(locks):
    if len(locks)!=4 or sorted(k['outer'] for k in locks)!=list(range(4)):raise ValueError('four locks')
    c=Counter(k['recipe'] for k in locks)
    return min(c,key=lambda k:(-c[k],k))

def lock_once(path,record):
    data=json.dumps(record,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:f.write(data+'\n')
