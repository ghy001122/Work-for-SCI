"""Rebuild each registered fold-specific physical map from donor masks and spectra."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def verify(root):
    sys.path.insert(0,str(root/'src/original'))
    sys.path.insert(0,str(root/'src'))
    from physics import RAMAN,raman_ir,support_window,deformation,push
    masks={}
    for fold in range(4):
        with np.load(root/'cache'/f'stress_s2026_f{fold}_library.npz') as z:
            for name,m in zip(z['ids'],z['ir_mask']):
                if name in masks and not np.array_equal(masks[name],m):raise ValueError(name)
                masks[name]=m
    with np.load(root/'cache/replay_internal_truth.npz') as z:
        names=z['ids'];signal=z['raman'];observed=z['mask']
    loc={s:i for i,s in enumerate(names)}
    mask={s:raman_ir(np.zeros_like(m,dtype=float),m)[1] for s,m in masks.items()}
    source=pd.read_csv(root/'tables/transport_maps.csv')
    groups=source.groupby(['fold','sample_id','donor_id','band'])
    families={'linear':1,'log':2}
    max_difference=0.;checked=0;first_donors={}
    for (fold,sid,did,band),rows in groups:
        i=loc[sid];j=loc[did]
        original=root/'cache/seed2026'/f'fold{fold}'/'outer/source'
        if (fold,sid) not in first_donors:
            with np.load(original/f'fp130_h0_i{i:03}.npz') as z:first_donors[fold,sid]=int(z['donors'][0])
        primary=first_donors[fold,sid]
        supported=(RAMAN>374)&(RAMAN<1428)&observed[j]&observed[primary]&mask[sid]&mask[did]&mask[names[primary]]
        win=support_window(supported,band)
        real=np.where(observed[j],signal[j],0.).astype(float)
        for o in rows.itertuples():
            delta=deformation(win,o.step,families[o.kind])
            spectrum=push(real,observed[j],delta);offset=np.abs(delta[win>0])
            actual=np.array([len(offset),np.median(offset),np.percentile(offset,95),np.max(abs(delta)),np.diff(RAMAN+delta).min(),
                             abs(2*(spectrum-real).sum()),np.max(abs((spectrum-real)[RAMAN<=374]))])
            ref=[o.support_bins,o.shift_median_cm,o.shift_p95_cm,o.shift_max_cm,o.min_grid_spacing_cm,o.abs_area_error,o.blind_max_change]
            diff=np.max(abs(actual-ref))
            if diff>1e-10:raise ValueError(f'Physical map differs at {sid}, {did}, {o.step}, {o.kind}')
            max_difference=max(max_difference,diff);checked+=1
    return checked,max_difference

if __name__=='__main__':
    print(verify(Path(__file__).resolve().parents[1]))
