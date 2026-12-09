"""Read archived spectra, independently score their registered releases and shape audits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .audit_shapes import shape_audit
from .report import BUDGETS, Roster, baseline_path, load_registered, save_ledgers, score, write_json, write_table
from .report_arm import regional_status, update_global


def sources(archive, seed):
    for arm, file in [('B','b.npz'),('B_G','bg.npz'),('B200plus50','b200plus50.npz')]:
        path = baseline_path(archive,seed,Path(file).stem)
        if path.is_file(): yield arm, [('original', path, None)]
    if seed != 2026: return
    root = archive / f'reports/seed-{seed}'
    for donor in ['S0', 'S0p', 'S4']:
        for name in ['pure_donor','M3','equal','amplitude','B10']:
            folder = root/'controls'/donor/name
            yield donor+'_'+name, [(point, folder/point/'published.npz', None) for point in ['original',*BUDGETS]]
    yield 'S4_legacy', [(point, root/'S4'/point/'correct/published.npz', root/'S4'/point/'fixed_swap/published.npz') for point in ['raw050',*BUDGETS]]


def main(bundle, archive, run):
    roster=Roster(bundle)
    for seed in (2026, 2027, 2028):
        for arm, paths in sources(archive, seed):
            dest = run/'scores'/f'seed-{seed}'/('archive_'+arm)
            if (dest/'SCORED.json').is_file(): continue
            frames = {name:[] for name in ['race_live.csv','baseline_physics.csv','baseline_physics_si.csv']}
            for point, file, swap_file in paths:
                indices, release=load_registered(file, roster)
                pred=release['pred']
                main=score(roster, indices, pred)
                save_ledgers(dest/point/'correct', main)
                if swap_file:
                    swidx, sw=load_registered(swap_file, roster)
                    swap=score(roster, swidx, sw['pred'])
                    main['macro']['query_swap_delta_f1']=main['macro']['macro_f1']-swap['macro']['macro_f1']
                else: main['macro']['query_swap_delta_f1']=np.nan
                shape, specimens=shape_audit(roster,indices,pred,main['truth'])
                tag=dict(arm='archive_'+arm, point=point, seed=seed, provenance='archived_spectrum_rescored')
                write_table(dest/point/'baseline_physics_specimens.csv',specimens)
                frames['baseline_physics.csv'].append(shape[[c for c in shape if not c.startswith('si_')]].assign(**tag))
                frames['baseline_physics_si.csv'].append(shape[['fold','n_specimens','n_species']+[c for c in shape if c.startswith('si_')]].assign(**tag))
                macro = dict(scope='macro', **main['macro'], score_budget_status=regional_status(main['macro']['actual_fp'],BUDGETS[point]) if point in BUDGETS else 'original')
                frames['race_live.csv'].append(pd.concat([pd.DataFrame([macro]),main['species'].assign(scope='species')],ignore_index=True).assign(**tag))
            for name, tables in frames.items(): write_table(dest/name,pd.concat(tables,ignore_index=True))
            write_json(dest/'SCORED.json',dict(arm=arm,seed=seed,source=[str(p) for _,p,_ in paths],checkpoint='four_complete_frozen_folds'))
            print(seed,arm,flush=True)
    update_global(run,['race_live.csv','baseline_physics.csv','baseline_physics_si.csv'])


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    for x in ['bundle','archive','run']: p.add_argument('--'+x,required=True,type=Path)
    a=p.parse_args(); main(a.bundle,a.archive,a.run)
