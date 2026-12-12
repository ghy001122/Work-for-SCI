"""Score application outputs against original internal targets after model lock."""
import numpy as np
import pandas as pd
from common import RUN,cohort,load_npz,atomic_frame,save_json
from analysis_tools import collect
def main():
    d,r=cohort(2026);methods=['B','S4_B10','Transformer']
    rows={}; timing=[];specimens=[];sp=[];published={};receipt={}
    old={}
    for pt in ['fp130','fp100']:
        for arm in methods:old[pt,arm]=load_npz(RUN/'cache/releases/seed2026'/pt/f'{arm}.npz')['pred']
    for f in range(4):
        z=load_npz(RUN/'cache'/f'stress_s2026_f{f}_output.npz')
        for n,(sid,cond) in enumerate(zip(z['ids'],z['condition'])):
            i=d.index[sid];assert d.folds[i]==f
            for ti,arm in enumerate(methods+['S4-Lite10']):
                if cond=='clean' and np.isfinite(z['timing'][n,ti]):
                    timing.append(dict(fold=f,sample_id=sid,method=arm,milliseconds=1000*z['timing'][n,ti]))
            for j,pt in enumerate(['fp130','fp100']):
                anchor=z['S4_B10'][n,j]
                for arm in methods:
                    y=z[arm][n] if arm=='B' else z[arm][n,j]
                    if cond=='clean':
                        err=float(np.max(abs(y-old[pt,arm][i])));key=pt+'_'+arm
                        receipt[key]=max(err,receipt.get(key,0.))
                    rows.setdefault((pt,arm,str(cond)),[]).append((i,y,anchor,-1 if arm=='B' else (int(np.any(z['actions'][n,j])) if arm=='Transformer' else 0)))
    if max(receipt.values())>1e-6:raise ValueError(f'Clean application parity failed: {receipt}')
    tables=[]
    for (pt,arm,cond),records in rows.items():
        records.sort(key=lambda x:x[0]);assert len(records)==160
        m,sm,s,_,_=collect(d,r,records)
        tags=dict(evidence='internal OOF clean or fixed perturbation',point=pt,method=arm,condition=cond)
        tables.append(dict(**tags,**m));specimens.append(sm.assign(**tags));sp.append(s.assign(**tags))
    for name,frame in [('stress',pd.DataFrame(tables)),('stress_specimens',pd.concat(specimens)),('stress_species',pd.concat(sp)),('timing_samples',pd.DataFrame(timing))]:
        atomic_frame(RUN/'tables'/f'{name}.csv',frame)
    save_json(RUN/'reports/clean_parity.json',receipt)
    print(receipt)
if __name__=='__main__':main()
