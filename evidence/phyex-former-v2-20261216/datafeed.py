"""Role-scoped PhyEx v2 CPU adapter. Run from project root with explicit keys.
Examples: python -B runs/PhyEx-Former-v2/datafeed.py probe0 train0 val0
Only train/refit touch their own targets; no pub or calibration targets here.
"""
import os, sys, time, re, json, gc
from pathlib import Path
from functools import lru_cache
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[var]="1"
import numpy as np
R=Path(__file__).resolve().parent
V=R/'PhyExV2'; C=R/'cache'; PSG=R.parent/'PhysRoute-Former-PSG'
sys.path[:0]=[str(PSG/'src'),str(V/'kit'),str(V/'ops')]
import roles, m1, base, front, frozen_geometry as geom
import torch, wiring, physical_route, bridge
torch.set_num_threads(1)
C.mkdir(exist_ok=True)
roles.K=C # old role metadata may not exist; never write into frozen runs
old=front.C; front.C=m1.DAP/'cache'; front.geometry(0); front.C=old

def readm1(key,z,f):
    path=PSG/'cache'/f'{key}_m1.npz'
    fields='donor mu w valid members member_ok member_src'.split()
    if path.is_file():
        with np.load(path) as ar:
            for k in ('i','c','scope','stream'):assert np.array_equal(ar['_'+k],z[k])
            return {k:ar[k] for k in fields}
    rows=[m1.compute(m1.library(f,s),int(st),int(c),int(i))
          for s,st,c,i in zip(z['scope'],z['stream'],z['c'],z['i'])]
    return {k:np.stack([r[k] for r in rows]) for k in fields}

def refdist(f,s,lib):
    path=C/f'dref_{f}_{s}.npz'
    if path.is_file():return np.load(path)['d']
    # Where inner0 fit = the corresponding nested1+2 training queries, the
    # archived out-of-species D distances have exactly that support.
    if s=='inner0':
        with np.load(m1.DAP/'cache'/f'train{f}.npz') as a:
            assert set(lib.fit)==set(a['i']) and len(a['i'])==len(lib.fit)*5
            for sub in ['nested1','nested2']:
                assert set(base.scopes()[f'{f}/{sub}']['fit'])<=set(lib.fit)
            ds=a['dist'][:,0]; source='archived train nested crossfit, D, stream 0'
    else:
        ds=[];source='D shortlist and frozen D ordering, stream 0, leave species out'
        for i in lib.fit:
            sp=lib.d['species'][i]
            for c in range(5):
                sh=lib.shortlist(0,c,i,0,sp);rank=lib.order(sh,0)
                if len(rank):
                    assert lib.d['species'][sh[0][rank[0]]]!=sp
                    ds.append(sh[3][rank[0]])
                else:ds.append(np.nan)
        ds=np.asarray(ds)
    d=np.sort(ds[np.isfinite(ds)])
    base.write(path,d=d,fit=lib.fit,source=source)
    return d

def expand(z,rows,augment):
    rr=[];ii=[]
    for n in rows:
        j=int(z['idx'][n]); pool=[j]
        if augment:
            for t in np.flatnonzero(z['legal'][n]):
                if not any(np.array_equal(z['ys'][n,t],z['ys'][n,h]) for h in pool):pool.append(t)
        rr.extend([n]*len(pool));ii.extend(pool)
    return np.array(rr),np.array(ii)

def scope_batch(key,z,m,f,s,rows,augment):
    begin=time.perf_counter()
    lib=m1.library(f,s);d=lib.d
    assert not set(z['species'][rows]) & set(d['species'][lib.fit])
    rr,j=expand(z,rows,augment)
    i=z['i'][rr];c=z['c'][rr];st=z['stream'][rr]
    if key.startswith('pubcal'):
        ref=json.loads((m1.OLD/'configs'/f'scale{f}.json').read_text())['d']
        risk=bridge.distance_percentile(z['dist'][rr],ref)
    elif key.startswith('pub'):
        with np.load(m1.OLD/'cache'/f'{key}.npz') as ar:risk=ar['risk'][rr,0]
    else:
        risk=bridge.distance_percentile(z['dist'][rr],refdist(f,s,lib))
    h={k:v[rr] for k,v in m.items()}; ys=z['ys'][rr]
    h.update(anchor=z['ys'][rr,j],ys=ys)
    assert np.array_equal(z['anchor'][rr],ys[np.arange(len(rr)),z['idx'][rr]])
    start=time.perf_counter()
    first=np.stack([physical_route.repair(y,t,a,z['sig'][r,t],z['fill'][r,t],z['support'][r,t])[0]
                    for r,t,a,y in zip(rr,j,risk,ys)])
    assert first.dtype==np.float64 and np.isfinite(first).all()
    after_first=time.perf_counter()
    a=wiring.make_batch(h,z['donor'][rr],(d['y'],d['ym'],d['species']),lib.fit,d['x'][st,c,i],d['mask'][c,i])
    trialmu=np.where(a['ok'].numpy(),h['mu']+a['evidence'].numpy()[...,0]*8,0)
    out={k:z[k][rr] for k in 'i c scope stream species half ids'.split()}
    out.update(first=first,idx=j,donor=h['donor'],expert_ids=z['donor'][rr],risk=risk,ys=ys,
               trial_mu=trialmu,member_src=h['member_src'],orig_row=rr)
    out.update({'input_'+k:v.numpy() for k,v in a.items()})
    t=time.perf_counter()
    if augment:
        # Restrict even the target decoder to the unique rows in this training block.
        ids,inv=np.unique(i,return_inverse=True)
        tr=[geom.Truth(y,ym) for y,ym in zip(*[m1.selected_rows(base.C/'inputs2026.npz',k,ids) for k in ('y','ym')])]
        role='refit' if key.startswith('refit') else 'train'
        lab,ident=wiring.train_targets(role,[tr[n] for n in inv],ys,a,torch.from_numpy(first))
        out.update({'label_'+k:v.numpy() for k,v in lab.items()})
        identity=np.zeros((*a['ok'].shape,max(1,max(map(len,ident.values()),default=0))),np.int16)
        for (n,q),v in ident.items():identity[n,q,:len(v)]=v
        out['identity']=identity
    print(key,s,len(rr),'ok',int(a['ok'].sum()),'first',int(np.any(first!=h['anchor'],axis=1).sum()),
          'seconds setup,first,pool,targets',np.round([start-begin,after_first-start,t-after_first,time.perf_counter()-t],3),flush=True)
    return out

def build(key):
    path=C/f'{key}.npz'
    if path.is_file():
        print('reuse',key,flush=True);return
    start=time.perf_counter()
    probe=key.startswith('probe'); source=key.replace('probe','train')
    f=m1.fold(key);augment=source.startswith(('train','refit'))
    if source.startswith('val'):assert (PSG/'cache'/f'{source}_neural.npz').exists()
    z=roles.load(source);m=readm1(source,z,f)
    chunks=[]
    take=np.ones(len(z['i']),bool)
    if probe:take=z['i']==z['i'][0]
    for s in np.unique(z['scope'][take]):
        rows=np.flatnonzero(take & (z['scope']==s))
        chunks.append(scope_batch(source,z,m,f,s,rows,augment))
    if augment:
        width=max(block['identity'].shape[-1] for block in chunks)
        for block in chunks:
            ar=block['identity'];block['identity']=np.pad(ar,((0,0),(0,0),(0,width-ar.shape[-1])))
    order=np.argsort(np.concatenate([a['orig_row'] for a in chunks]),kind='stable')
    merged={k:np.concatenate([a[k] for a in chunks])[order] for k in chunks[0]}
    if not augment:assert np.array_equal(merged['i'],z['i']) and np.array_equal(merged['c'],z['c'])
    chunks.clear()
    base.write(path,**merged)
    print('done',key,len(np.unique(merged['species'])),len(np.unique(merged['i'])),len(order),round(time.perf_counter()-start,2),'s',flush=True)

if __name__=='__main__':
    for key in sys.argv[1:]:
        build(key)
        m1.library.cache_clear();front.Library.density.cache_clear();front.Library.assets.cache_clear();gc.collect()
