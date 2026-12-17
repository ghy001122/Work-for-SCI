"""Forward-only replay of the frozen Repair ensemble on the Omega scope."""
from om import V,SEEDS,meta,diskdata,paths,read,load,fitgrp,cache,save
from omega_upstream import decode,train
import numpy as np
import time

def replay(name):
    import torch
    from train_core import ensemble
    from bridge import build,output
    from bank.bank_features import scope_mask
    from selection import predict,readout
    torch.set_num_threads(1)
    stamp=time.perf_counter()
    tr,q,h,suffix,j=decode(name)
    assert (len(tr)==3 and suffix in ('_stress','_strict')) or (len(tr)==4 and q==4)
    t=fitgrp(name)
    d=diskdata(name)
    fit=read(paths(name)['upstream'],'fit')['fit']
    m=meta();sp=m['sp']
    np.testing.assert_array_equal(fit,np.flatnonzero(np.isin(m['fold'],tr)))
    eligible=scope_mask(sp[fit],88,excluded=[] if q==4 else sp[d['i']])
    assert np.isin(d['source'][d['source']>=0],fit).all()
    block,S,menus=build(d,eligible,float(d['amp']))
    lock=load(V/'locks'/f'f{q}.json')['Repair']['lock']
    weights=[]
    for seed in SEEDS:
        model=torch.load(V/'runs'/('t'+t)/f'Repair_{seed}.pt',map_location='cpu',weights_only=True)
        assert model['attention'] and model['schema']=='bank_rates_v1' and model['names']==train(t)
        assert model['seed']==seed
        weights.append(model)
    scores=ensemble(weights,block)
    pick=predict(*scores,block['legal'],block['is_alt'],lock)
    y=output(S,menus,pick)
    assert np.isfinite(y).all() and np.array_equal(np.any(y!=S,1),pick>=0)
    extra={}
    if suffix=='_strict' and not j:
        top,_=readout(*scores,block['legal'],block['is_alt'],'JOINT')
        raw=output(S,menus,top)
        assert np.array_equal(top>=0,block['legal'].any(1))
        assert np.array_equal(np.any(raw!=S,1),top>=0)
        kind=np.array(['KEEP' if p<0 else 'ALT' if block['is_alt'][j,p] else 'ADD' for j,p in enumerate(top)])
        extra=dict(joint=raw,joint_index=top,joint_kind=kind)
    if q==4:
        historical=read(V/'predictions/t0123_q4.npz','S Repair i c')
        for k in ('i','c'):np.testing.assert_array_equal(d[k],historical[k])
        np.testing.assert_array_equal(historical['S'],S)
        np.testing.assert_array_equal(historical['Repair'],y)
    return dict(i=d['i'],c=d['c'],y=y,pick=pick,elapsed=np.array(time.perf_counter()-stamp),**extra)

def repair(name):
    path=cache('repair',name)
    if not path.is_file():save(path,**replay(name))
    d=read(path)
    shared=read(paths(name)['shared'],'i c')
    assert all(np.array_equal(shared[k],d[k]) for k in ('i','c'))
    return d['y']

def joint(name):
    """Ungated JOINT first choice on V's original 80-slot menu. KEEP only if empty."""
    assert name.endswith('_strict')
    path=cache('repair',name)
    if not path.is_file():repair(name)
    return read(path,'joint')['joint']

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        print(name,repair(name).shape,flush=True)
