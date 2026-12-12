"""Run-local paths, IO, scoped retrieval and original identities."""
from pathlib import Path
import sys, os, json, tempfile
import numpy as np
import pandas as pd

RUN=Path(__file__).resolve().parents[1]
ROOT=RUN.parents[1]
sys.path.insert(0,str(ROOT))
OLD=ROOT/'temp/PhySpec-Bridge-final/physpec-final-11'
PUBLIC=ROOT/'temp/github-publication-20261209/Work-for-SCI'
BUNDLE=PUBLIC/'evidence/specbridge-v2-20261209/kit/inputs/anchor_only'
DESIGN=json.loads((RUN/'configs/design.json').read_text(encoding='utf8'))

def save_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as f:
        np.savez_compressed(f,**arrays);tmp=f.name
    os.replace(tmp,path)

def save_json(path,record):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,mode='w',encoding='utf8',delete=False) as f:
        json.dump(record,f,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x));tmp=f.name
    os.replace(tmp,path)

def load_npz(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def cohort(seed):
    from specbridge_v2.data import Cohort
    from specbridge_v2.scoring import Roster
    return Cohort(BUNDLE,seed,OLD/'baseline_paths.json'),Roster(BUNDLE)

def pool_assets(d,fit):
    from physpec_bridge.asset import FastDonors,training_background
    from specbridge_v2.training import learn_ranker
    fit=np.sort(fit)
    name=np.packbits(np.isin(np.arange(len(d.ids)),fit)).tobytes().hex()
    path=RUN/'cache/libraries'/f'{name}.npz'
    if path.exists():
        a=load_npz(path)
        assert np.array_equal(a['ids'],d.ids[fit])
        bank=FastDonors(d,fit,'S4',{k[2:]:v for k,v in a.items() if k.startswith('r_')})
        return bank,{k[2:]:v for k,v in a.items() if k.startswith('s_')},a['lp']
    rank=learn_ranker(d,fit);bank=FastDonors(d,fit,'S4',rank);scale=bank.fit_scale()
    lp=training_background(d,fit)
    save_npz(path,ids=d.ids[fit],lp=lp,**{'r_'+k:v for k,v in rank.items()},**{'s_'+k:v for k,v in scale.items()})
    return bank,scale,lp

def retrieve(d,bank,scale,x,m):
    from specbridge_v2.data import distance,feature,amplitude
    rows,mu,density,_=bank.pool(None)
    dd=distance(x,m,d.ir[rows],d.ir_mask[rows])
    order=np.lexsort((d.ids[rows],dd))
    short=order[np.isfinite(dd[order])][:10]; cs=rows[short]
    if not len(cs):raise ValueError('No overlapping training donor')
    feats=np.stack([feature(x,m,d.ir[j],d.ir_mask[j],np.where(d.mask[j],d.raman[j],mu),d.mask[j]) for j in cs])
    r=bank.ranker
    scores=-2*dd[short]+density[short]+.25*np.ptp(dd[short])*np.tanh(((feats-r['mu'])/r['sd'])@r['coef']+r['intercept'])
    idx=[];seen=set()
    for k in np.lexsort((d.ids[cs],-scores)):
        if d.species[cs[k]] not in seen:
            idx.append(k);seen.add(d.species[cs[k]])
        if len(idx)==5:break
    amps=np.array([amplitude(scale,feats[k]) for k in idx])
    return cs[idx],amps,mu

def perm_index(d,held,seed):
    # Rows exchange only between different species. Each permutation is a bijection.
    from scipy.optimize import linear_sum_assignment
    rng=np.random.default_rng(seed); species=d.species[held]
    cost=rng.random((len(held),len(held)))+100*(species[:,None]==species[None,:])
    r,c=linear_sum_assignment(cost)
    if np.any(species[r]==species[c]):raise ValueError('No foreign-species permutation')
    return dict(zip(held[r],held[c]))

def atomic_frame(path, frame):
    from specbridge_v2.scoring import write_table
    write_table(path,frame)
