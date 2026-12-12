"""Build candidates per legal library; training supervision and query spectra are separate files."""
import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
from common import RUN,OLD,DESIGN,cohort,pool_assets,retrieve,perm_index,save_json,save_npz,load_npz
from physics import build,log_channels
from specbridgex.a_data import random_groups
from physpec_bridge.geometry import Truth
from physpec_bridge.simple_worker import simple_directions

def candidate_metrics(y,mask,predictions):
    truth=Truth(y,mask)
    n=sum(len(t) for _,_,t in truth.sections)
    m=np.stack([truth.evaluate(p) for p in predictions])
    return np.column_stack((m[:,0],m[:,1],n-m[:,0],np.sqrt(m[:,2])))

def cpath(seed,fold,scope):
    return RUN/'cache'/f'seed{seed}'/f'fold{fold}'/scope

def primary_donor(d,j,amp,fill):
    return amp*np.where(d.mask[j],d.raman[j],fill).astype(float)

def build_scope(d,roster,seed,fold,scope,fit,held,archive_inner=None,outer=False):
    folder=cpath(seed,fold,scope)
    if (folder/'complete.json').exists():return
    if set(d.species[fit])&set(d.species[held]):raise ValueError('Invalid fitting species')
    bank,scale,lp=pool_assets(d,fit)
    holdmaps=[perm_index(d,held,s) for s in DESIGN['real_ir_permutation_seeds']]
    halfmap={s:j%2 for j,s in enumerate(sorted(set(d.species[held])))}
    halves=d.halves[held] if outer else np.array([halfmap[s] for s in d.species[held]])
    pools={int(i):retrieve(d,bank,scale,d.ir[i],d.ir_mask[i]) for i in held}
    points=['fp130','fp100'] if outer else ['fp130']
    release=OLD/'releases'/f'seed-{seed}'/'S4_B10'/f'fold{fold}'
    if outer:
        thresholds=pd.read_csv(release/'thresholds.csv')
    else:
        archive=OLD/'training'/f'seed-{seed}'/'S4_B10'/f'fold{fold}'/f'inner_{archive_inner}'/'thresholds.csv'
        if archive_inner is not None and archive.exists():
            thresholds=pd.read_csv(archive)
        else:
            src={'S4':{int(i):(primary_donor(d,j[0],amp[0],mu),d.ids[j[0]]) for i,(j,amp,mu) in pools.items()}}
            _,rec=simple_directions(d,roster,src,lp,'S4_B10',held,halves,False,points)
            thresholds=pd.DataFrame(rec)
    destination=folder/'source';target=folder/'labels'; spectra_folder=folder/'spectra'
    destination.mkdir(parents=True,exist_ok=True)
    max_error=0.
    for point in points:
        check=load_npz(release/f'{point}.npz') if outer else None
        lookup={s:k for k,s in enumerate(check['sample_id'])} if outer else {}
        for pos,i in enumerate(held):
            js,amp,mu=pools[int(i)]
            donors=[(d.ir[j],d.ir_mask[j],d.raman[j],d.mask[j],mu,a) for j,a in zip(js,amp)]
            background=d.b[i] if outer else lp
            perm_rows=np.array([pm[i] for pm in holdmaps],int)
            perm=[(d.ir[p],d.ir_mask[p]) for p in perm_rows]
            base,meta,feat=build(d.ir[i],d.ir_mask[i],perm,donors,1.,np.zeros(625))
            # base is the unscaled, candidate-specific donor mixture; g,c apply equally to all.
            for direction in ((0,1) if outer else (int(halves[pos]),)):
                threshold=thresholds[(thresholds.point==point)&(thresholds.score_half==direction)].iloc[0]
                assert set(str(threshold.adapt_ids).split('|'))==set(d.ids[held[halves!=direction]])
                gain=.9*float(threshold.g)*float(threshold.c_base)
                pred=gain*base+.1*np.asarray(background,float)
                name=f'{point}_h{direction}_i{i:03}.npz'
                if outer and direction==halves[pos]:
                    k=lookup[d.ids[i]]
                    assert check['donor_id'][k]==d.ids[js[0]]
                    max_error=max(max_error,float(np.max(np.abs(check['pred'][k]-pred[0]))))
                    if max_error>1e-7:raise ValueError(f'Frozen S4 identity mismatch {max_error}')
                save_npz(destination/name,index=i,donors=js,perm=perm_rows,meta=meta,features=feat,
                         gain=gain,background=background,anchor_donor=base[0],half=halves[pos])
                save_npz(spectra_folder/name,pred=pred)
                if not outer: # Held-out targets for training-side labels only.
                    save_npz(target/name,metrics=candidate_metrics(d.raman[i],d.mask[i],pred))
    save_json(folder/'complete.json',dict(seed=seed,fold=fold,scope=scope,points=points,
              fit_ids=d.ids[fit].tolist(),query_ids=d.ids[held].tolist(),fit_species=sorted(set(d.species[fit])),
              query_species=sorted(set(d.species[held])),background='B' if outer else 'LP10',
              identity_max_abs_error=max_error if outer else None))
    print('prepared',seed,fold,scope,len(held),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['inner','outer','corpus'])
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--fold',type=int,nargs='+',default=[0,1,2,3]);a=p.parse_args()
    d,r=cohort(a.seed)
    if a.stage=='corpus':
        save_npz(RUN/'cache/internal_corpus.npz',ids=d.ids,species=d.species,folds=d.folds,halves=d.halves,
                 channels=np.stack([log_channels(x,m) for x,m in zip(d.ir,d.ir_mask)]),
                 donor_raman=d.raman,donor_mask=d.mask,axis=d.axis)
        return
    for f in a.fold:
        train=np.flatnonzero(d.folds!=f);groups=random_groups(d,train,a.seed+f)
        if a.stage=='outer':
            build_scope(d,r,a.seed,f,'outer',train,np.flatnonzero(d.folds==f),outer=True)
        else:
            for k,g in enumerate(groups):
                build_scope(d,r,a.seed,f,f'inner{k}',np.setdiff1d(train,g),g,archive_inner=k)
            for k in (1,2):
                build_scope(d,r,a.seed,f,f'nested{k}',groups[3-k],groups[k])
if __name__=='__main__':main()
