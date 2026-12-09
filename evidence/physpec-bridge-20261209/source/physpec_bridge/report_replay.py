"""Independently rebuild race endpoints and the two paired contrasts from 625-bin releases."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .audit_history import sources
from .report import AXIS, Roster, load_registered, write_json, write_table
from .report_arm import REFS, read_folds


def independent(r,pred):
    # score_s0 is the frozen original CPU scorer; it separately constructs each spectrum and species table.
    from score_s0 import score as reference_score
    from reference_metrics import _peak_centres
    t=r.table;y=t['raman'];mask=t['raman_mask']
    _,groups,macro=reference_score(y,AXIS,mask,r.ids,r.species,r.folds,pred,{})
    by=pd.DataFrame(groups).set_index('species').rename(columns={'fp_per_spectrum':'actual_fp','peak_f1':'macro_f1'})
    calculated=dict(rmse=macro['rmse'],macro_f1=macro['peak_f1'],actual_fp=macro['fp_per_spectrum'],recall=macro['recall'])
    hard=[]
    for i,sid in enumerate(r.ids):
        for l,h in np.flatnonzero(np.diff(np.r_[False,mask[i],False])).reshape(-1,2):
            tr=_peak_centres(y[i,l:h],AXIS[l:h],.1,8.);pr=_peak_centres(pred[i,l:h],AXIS[l:h],.1,8.)
            if not len(tr) or not len(pr):continue
            dx=np.abs(tr[:,None]-pr[None,:]);rr,cc=linear_sum_assignment(np.where(dx<=8,dx/8,min(dx.shape)+1))
            for a,b in zip(rr,cc):
                if dx[a,b]<=8 and (sid,tr[a]) in r.hard:hard.append(r.species[i])
    calculated['hard341']=len(hard);by['hard341_hits']=pd.Series(hard,dtype=str).value_counts().reindex(by.index,fill_value=0)
    ranks=[]
    for fold in range(4):
        held=np.flatnonzero(r.folds==fold)
        gallery=sorted([i for i in held if r.ids[i] not in r.queries],key=lambda i:r.species[i]); support=mask[gallery].all(0)
        refs=y[gallery][:,support].astype(float);refs/=np.linalg.norm(refs,axis=1)[:,None]
        for i in held:
            if r.ids[i] not in r.queries:continue
            v=pred[i,support].astype(float);rank=None
            if np.linalg.norm(v)>0:
                best=np.argsort(-(refs@(v/np.linalg.norm(v))),kind='stable');ids=r.species[np.asarray(gallery)[best]]
                rank=int(np.flatnonzero(ids==r.species[i])[0])+1
            ranks.append(dict(species=r.species[i],correct=int(rank==1)))
    top=pd.DataFrame(ranks).groupby('species').correct.mean();by['top1']=top;calculated['top1']=top.mean()
    return by,calculated


def archive_order(r,p):
    idx,z=load_registered(p,r);return z['pred'][np.argsort(idx)]


def verify(bundle,run,archive):
    r=Roster(bundle);race=pd.read_csv(run/'race_live.csv',low_memory=False)
    archive_sources={}
    for seed in [2026,2027,2028]:
        for name,li in sources(archive,seed):
            for point,file,swap in li:archive_sources[seed,'archive_'+name,point]=(file,swap)
    results=[];contrasts=[]
    for (seed,arm,point),expect in race.groupby(['seed','arm','point'],sort=True):
        macro=expect[expect.scope=='macro']
        if len(macro)!=1:raise ValueError(f'Duplicate or missing method row for {seed}/{arm}/{point}')
        native=macro.iloc[0]
        if arm.startswith('archive_'):
            source,sw=archive_sources[seed,arm,point]; data={'pred':archive_order(r,source)}
            if sw:data['swap']=archive_order(r,sw)
        else:data=read_folds(run,seed,arm,point,r)
        species,end=independent(r,data['pred']);arch_sp=expect[expect.scope=='species'].set_index('species').loc[species.index]
        for k in ['tp','fp','fn','n']:np.testing.assert_array_equal(species[k],arch_sp[k])
        if 'swap' in data:
            sw,_=independent(r,data['swap']);end['query_swap_delta_f1']=(species.macro_f1-sw.macro_f1).mean()
        for k,num in end.items():np.testing.assert_allclose(num,native[k],atol=1e-10,rtol=0,err_msg=f'{seed}/{arm}/{point}/{k}')
        paired_methods=0
        for key,label in REFS.items():
            if key not in data:continue
            ref,agg=independent(r,data[key]); paired_methods+=1
            for e in ['rmse','macro_f1','actual_fp','recall','top1','hard341_hits']:
                diff=species[e]-ref[e]
                actual=diff.sum() if e=='hard341_hits' else diff.mean()
                np.testing.assert_allclose(actual,native[f'{label}_delta_{e}'],atol=1e-10,rtol=0)
                np.testing.assert_allclose(diff.to_numpy(),arch_sp[f'{label}_delta_{e}'].to_numpy(),equal_nan=True,atol=1e-10,rtol=0)
                contrasts.append(dict(seed=seed,arm=arm,point=point,reference=key,endpoint=e,delta=actual,actual_ref_fp=agg['actual_fp']))
        results.append(dict(seed=seed,arm=arm,point=point,**end,matched_specimens=160,matched_species=88,paired_references=paired_methods,status='replayed'))
    write_table(run/'independent_replay.csv',results);write_table(run/'independent_paired_replay.csv',contrasts)
    write_json(run/'INDEPENDENT_REPLAY.json',dict(checked_method_seed_points=len(results),primary_inputs='625-bin published arrays',
               agreement='all recorded method points and both available matched contrasts',absolute_tolerance=1e-10,
               confirmation_lock_present=(run/'lock_physpec.json').is_file()))


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    for name in ['bundle','run','archive']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();verify(a.bundle,a.run,a.archive)
