"""Matched-seed, species-paired confirmation from frozen spectral arrays."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from specbridge_v2.scoring import Roster, summarize, write_table
from .report import BUDGETS, baseline_path, load_registered, score
from .report_arm import REFS, paired_columns, read_folds, regional_status


def paired_interval(df, level):
    rng=np.random.default_rng(2026)
    groups=[group.delta.to_numpy() for _,group in df.sort_values('species').groupby('fold')]
    dist=sum(rng.choice(g,(10000,len(g)),replace=True).sum(axis=1) for g in groups)/len(df)
    return np.quantile(dist,[(1-level)/2,1-(1-level)/2])


def paired_p(values):
    rng=np.random.default_rng(2026)
    obs=abs(values.mean())
    null=abs((rng.choice([-1.,1.],(10000,len(values)))*values).mean(axis=1))
    return (1+(null>=obs-1e-15).sum())/10001


def holm(raw):
    order=np.argsort(raw,kind='stable')
    adjusted=np.empty(len(raw))
    adjusted[order]=np.minimum(1.,np.maximum.accumulate(np.asarray(raw)[order]*np.arange(len(raw),0,-1)))
    return adjusted


def score_species(r, idx, x):
    samples,_,_=r.measure(idx,x,ledger=False)
    return summarize(samples)[0]


def comparison(neural, reference, point, name, seeds, family):
    cols=['species','fold','seed']
    paired=neural.merge(reference,on=cols,suffixes=('_n','_r'),validate='one_to_one')
    if len(paired)!=len(seeds)*88 or paired.groupby('species').size().nunique()!=1:
        raise ValueError(f'Incomplete matched seeds/species for {name} at {point}')
    ref_fp=paired.groupby('species').actual_fp_r.mean().mean()
    cand_fp=paired.groupby('species').actual_fp_n.mean().mean()
    rows=[]
    level=.9875 if family=='primary' else .95
    for metric in ['rmse','macro_f1']:
        paired['delta']=paired[metric+'_n']-paired[metric+'_r']
        by=paired.groupby(['fold','species'],as_index=False).delta.mean()
        lo,hi=paired_interval(by,level)
        rows.append(dict(scope='contrast', point=point, endpoint=metric, comparator=name, family=family,
                         contrast='locked_neural_minus_reference', seeds='|'.join(map(str,seeds)), n_species=len(by),
                         delta=by.delta.mean(), level=level, lower=lo, upper=hi, actual_fp_candidate=cand_fp,
                         actual_fp_reference=ref_fp, delta_actual_fp=cand_fp-ref_fp,
                         ref_macro_budget_status=regional_status(ref_fp,BUDGETS[point]),
                         raw_p=paired_p(by.delta.to_numpy()) if family=='mechanism' else np.nan))
    return rows


def run_confirmation(bundle, run, archive, neural, simple, no_query):
    if not (run/'lock_physpec.json').is_file(): raise ValueError('Representative lock required before confirmation')
    import json
    lock=json.loads((run/'lock_physpec.json').read_text(encoding='utf-8-sig'))
    for name, arm in [('neural',neural),('simple',simple),('no_query',no_query)]:
        if lock.get(name+'_arm',lock.get(name))!=arm:
            raise ValueError(f'Representative mismatch: {name}. Expected locked string key {name}_arm')
    r=Roster(bundle); ix=np.arange(len(r.ids))
    rows=[]; species_rows=[]
    for point,budget in BUDGETS.items():
        refs={}; candidates=[]
        def store_ref(name,sp,seed): refs.setdefault(name,[]).append(sp.assign(seed=seed))
        for seed in [2026,2027,2028]:
            nd=read_folds(run,seed,neural,point,r)
            main=score(r,ix,nd['pred']); candidates.append(main['species'].assign(seed=seed))
            counter={name:score(r,ix,nd[name]) for name in REFS}
            macro, local=paired_columns(main,counter,budget)
            species_rows.append(local.assign(seed=seed,point=point,arm=neural,budget=budget))
            rows.append(dict(**macro,seed=seed,point=point,arm=neural,budget=budget))
            for name,metrics in counter.items(): store_ref(name,metrics['species'],seed)
            for name,key in [('B','b'),('B_G','bg'),('B200plus50','b200plus50')]:
                path=baseline_path(archive,seed,key)
                if name=='B200plus50' and not path.exists(): continue
                idx,z=load_registered(path,r); store_ref(name,score_species(r,idx,z['pred']),seed)
            for alias,arm in [('no_query',no_query),('simple',simple)]:
                data=read_folds(run,seed,arm,point,r);store_ref(alias,score_species(r,ix,data['pred']),seed)
        # The other registered methods enter the panorama at their actual matched seeds.
        canonical={neural,simple,no_query,'archive_B','archive_B_G','archive_B200plus50'}
        for seed in [2026,2027,2028]:
            root=run/'scores'/f'seed-{seed}'
            for saved in sorted(root.glob(f'*/{point}/correct/species.csv')):
                arm=saved.parents[2].name
                if arm in canonical or not (saved.parents[2]/'SCORED.json').exists():continue
                store_ref(arm,pd.read_csv(saved),seed)
        main_sp=pd.concat(candidates,ignore_index=True)
        for name,by_seed in refs.items():
            ref=pd.concat(by_seed,ignore_index=True); seeds=sorted(ref.seed.unique().tolist())
            family='panorama'
            if point=='fp130' and name in ['B','B_G']:family='primary'
            if point=='fp130' and name in ['no_action_same_cg','no_query']:family='mechanism'
            rows.extend(comparison(main_sp[main_sp.seed.isin(seeds)],ref,point,name,seeds,family))
    result=pd.DataFrame(rows)
    mechanism=result.family=='mechanism'
    if mechanism.sum()!=4 or (result.family=='primary').sum()!=4: raise ValueError('Unexpected predeclared family sizes')
    result.loc[mechanism,'p_holm']=holm(result.loc[mechanism,'raw_p'])
    all_sp=pd.concat(species_rows,ignore_index=True)
    write_table(run/'confirmation.csv',pd.concat([result,all_sp],ignore_index=True,sort=False))
    write_table(run/'confirmation_species.csv',all_sp)
    return result[result.scope=='contrast']


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    for x in ['bundle','run','archive']:p.add_argument('--'+x,required=True,type=Path)
    for x in ['neural','simple','no-query']:p.add_argument('--'+x,required=True)
    a=p.parse_args();run_confirmation(a.bundle,a.run,a.archive,a.neural,a.simple,a.no_query)
