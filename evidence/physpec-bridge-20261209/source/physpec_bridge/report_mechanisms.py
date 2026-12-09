"""Locked harmonic and query ablations. The sensitivity replay consumes the champion's actual thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from specbridge_v2.scoring import Roster,write_table
from specbridge_v2.train import put_npz
from .report import BUDGETS,score
from .report_arm import METRICS,comparisons,read_folds
from .stats import paired_interval


def locked(run):return json.loads((run/'lock_physpec.json').read_text(encoding='utf-8-sig'))


def effect(main,ref,comparison,tag):
    left=main['species'].set_index('species').sort_index();right=ref['species'].set_index('species').loc[left.index]
    parts=[]
    for key in [*METRICS,'hard341_hits']:
        paired=pd.DataFrame(dict(fold=left.fold,delta=left[key]-right[key])).reset_index().dropna()
        lo,hi=paired_interval(paired,.95) if len(paired)>1 and key!='hard341_hits' else (np.nan,np.nan)
        full=float(paired.delta.mean()) if key!='hard341_hits' else int(paired.delta.sum())
        parts.append(dict(**tag,scope='macro',endpoint=key,comparison=comparison,delta=full,lower95=lo,upper95=hi,
                          n_species=len(paired),candidate_actual_fp=main['macro']['actual_fp'],reference_actual_fp=ref['macro']['actual_fp']))
        parts.extend(dict(**tag,scope='species',endpoint=key,comparison=comparison,species=s,fold=int(left.loc[s,'fold']),
                          delta=left.loc[s,key]-right.loc[s,key],candidate_actual_fp=left.loc[s,'actual_fp'],reference_actual_fp=right.loc[s,'actual_fp']) for s in left.index)
    return pd.DataFrame(parts)


def assets_for(run,bundle,seed,foundation,fold):
    from .asset import Assets
    from specbridge_v2.data import Cohort
    paths=run/'baseline_paths.json';d=Cohort(bundle,seed,str(paths) if paths.exists() else None)
    asset=Assets(d,np.flatnonzero(d.folds!=fold),foundation,seed,cache_dir=run/'asset_cache')
    return d,asset


def harmonic(bundle,run):
    r=Roster(bundle);idx=np.arange(160); lock=locked(run); arm=lock['neural_arm']
    repair=next((v for v in ('reserve2','cross050') if arm.endswith('_'+v)),None)
    ablation=arm+'_no_harmonic' if repair is None else arm[:-len(repair)-1]+'_no_harmonic_'+repair
    foundation='S4_B10' if '_S4_B10_' in arm else 'S0p_B10';reserve=2 if arm.endswith('reserve2') else 1
    root=run/'releases/seed-2026';coverage=[];rows=[]
    for f in range(4):
        matched=[json.loads((root/n/f'fold{f}/complete.json').read_text(encoding='utf-8')) for n in (arm,ablation)]
        if matched[0]['steps']!=matched[1]['steps'] or matched[0]['n_trainable']!=matched[1]['n_trainable']:
            raise ValueError(f'Harmonic comparison does not match fold {f} update count/capacity')
    for point in BUDGETS:
        full=read_folds(run,2026,arm,point,r);off=read_folds(run,2026,ablation,point,r)
        a=score(r,idx,full['pred']);b=score(r,idx,off['pred']);tag=dict(point=point,seed=2026,arm=arm)
        rows.append(effect(a,b,'explicit_seven_windows_minus_harmonic_removed',tag))
        folder=run/'mechanisms/harmonic'/point
        p=comparisons(b,a,folder,'explicit_seven_windows_minus_harmonic_removed',r);write_table(folder/'paired_peak_summary.csv',p)
        for f in range(4):
            d,asset=assets_for(run,bundle,2026,foundation,f)
            for i in np.flatnonzero(r.folds==f):
                item=asset.base_input(i,d.b[i]).build(full['g'][i],full['c_base'][i],reserve=reserve)
                centers={}
                for atom,feat in zip(item.atoms,item.features):
                    if atom.center<800:continue
                    bits=feat[55:62].astype(int)
                    if atom.index in centers and not np.array_equal(bits,centers[atom.index]):raise ValueError('Window validity differs for identical center')
                    centers[atom.index]=bits
                counts=sum(centers.values(),np.zeros(7,int))
                for j,name in enumerate(['2nu','a1+nu','a1-nu','a2+nu','a2-nu','a3+nu','a3-nu']):
                    coverage.append(dict(**tag,fold=f,species=r.species[i],sample_id=r.ids[i],window=name,legal_windows=int(counts[j]),
                                         candidate_centers_ge800=len(centers),coverage=counts[j]/len(centers) if centers else np.nan))
    write_table(run/'harmonic_ablation.csv',pd.concat(rows,ignore_index=True));write_table(run/'harmonic_window_coverage.csv',coverage)


def no_query(bundle,run,device,seeds):
    from .training import Predictor
    from .calibration import contexts
    r=Roster(bundle);idx=np.arange(160);lock=locked(run);arm=lock['neural_arm'];other=lock['no_query_arm']
    foundation='S4_B10' if '_S4_B10_' in arm else 'S0p_B10';reserve=2 if arm.endswith('reserve2') else 1
    all_effects=[]
    for seed in seeds:
        labels={pt:read_folds(run,seed,arm,pt,r) for pt in BUDGETS}; independent={pt:read_folds(run,seed,other,pt,r) for pt in BUDGETS}
        replays={pt:np.zeros((160,625)) for pt in BUDGETS}
        for fold in range(4):
            rows=np.flatnonzero(r.folds==fold);d,asset=assets_for(run,bundle,seed,foundation,fold)
            fi=[asset.base_input(i,d.b[i]) for i in rows]
            complete=json.loads((run/'releases'/f'seed-{seed}'/other/f'fold{fold}/complete.json').read_text(encoding='utf-8'))
            ck=run/'training'/f'seed-{seed}'/other/f'fold{fold}/outer'/f'step{complete["steps"]}.pt';model=Predictor(ck,device)
            for pt in BUDGETS:
                def replay(params):
                    items=[obj.build(params['g'][i],params['c_base'][i],reserve=reserve) for obj,i in zip(fi,rows)]
                    z=model(items);out=[]
                    for item,logits,i in zip(items,z,rows):
                        ctx=contexts([item],[logits],params['w_mse'][i])[0];out.append(item.render(ctx.choose(params['tau'][i])))
                    return np.stack(out)
                original=replay(independent[pt]);np.testing.assert_allclose(original,independent[pt]['pred'][rows],atol=1e-7,rtol=1e-7,
                    err_msg='No-query checkpoint must reproduce its own K3 release before replacing its calibrated thresholds')
                replays[pt][rows]=replay(labels[pt])
                dest=run/'mechanisms/no_query_champion_threshold'/f'seed-{seed}'/f'fold{fold}'
                put_npz(dest/(pt+'.npz'),dict(sample_id=r.ids[rows],species=r.species[rows],fold=r.folds[rows],raman_axis=r.table['raman_axis'],
                                               pred=replays[pt][rows],**{k:labels[pt][k][rows] for k in ['c_base','g','w_mse','tau']}))
        for pt in BUDGETS:
            candidate=score(r,idx,labels[pt]['pred']);sensitivity=score(r,idx,replays[pt]);separate=score(r,idx,independent[pt]['pred'])
            tag=dict(arm=arm,point=pt,seed=seed)
            all_effects.append(effect(candidate,sensitivity,'neural_minus_noquery_at_champion_settings',tag))
            all_effects.append(effect(sensitivity,separate,'noquery_champion_settings_minus_independent_settings',tag))
        write_table(run/'mechanisms/no_query_champion_threshold'/f'seed-{seed}'/'effects.csv',pd.concat(all_effects[-4:],ignore_index=True))
    files=sorted((run/'mechanisms/no_query_champion_threshold').glob('seed-*/effects.csv'))
    write_table(run/'no_query_sensitivity.csv',pd.concat([pd.read_csv(p) for p in files],ignore_index=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('action',choices=['harmonic','no-query']);p.add_argument('--run',required=True,type=Path)
    p.add_argument('--bundle',required=True,type=Path);p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int)
    a=p.parse_args()
    if a.action=='harmonic':harmonic(a.bundle,a.run)
    else:no_query(a.bundle,a.run,a.device,[a.seed] if a.seed else [2026,2027,2028])
