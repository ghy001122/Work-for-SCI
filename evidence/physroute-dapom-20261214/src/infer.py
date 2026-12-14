"""Frozen S3 CPU inference: one forward per grid plus the six fixed controls."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
from functools import lru_cache
from pathlib import Path
import time
import torch
import numpy as np
import features
import learn


R = Path(__file__).resolve().parents[1]


@lru_cache(None)
def _model(f,arm,ep):
    path = R/'checkpoints'/f'f{f}_{arm}_final_e{ep}.pt'
    ck = torch.load(path,map_location='cpu',weights_only=True)
    assert ck['epoch']==ep and ck['graph']==arm
    assert ck['signature']['purpose']=='refit' and ck['signature']['n_species']==66
    assert (features.outer_ir()['fold'][ck['signature']['sample']]!=f).all()
    model = learn.Router(arm)
    model.load_state_dict(ck['weights'])
    model.eval()
    return model,ck['stats']


def get(f,role,p,h,arm,z,x,ep):
    assert arm in ('att','mlp') and 0<ep<=6 and p in (0,1)
    assert (role=='formal' and h==-1) or (role=='cal' and h in (0,1))
    assert x is not None
    path = R/'cache'/f'{role}{f}_{p}_{h}_{arm}_e{ep}_scores.npz'
    base = features._base()
    labels = [('normal',None,None)]
    if role=='formal' and arm=='att':
        labels += [(name+str(j),kind,j) for name,kind in [('Query','query'),('Vote','votes')]
                   for j in range(3)]
    if path.exists():
        saved = base.read(path)
        assert np.array_equal(saved['i'],z['i']) and np.array_equal(saved['c'],z['c'])
        assert np.array_equal(saved['legal'],x['action_legal'])
    else:
        if torch.get_num_threads()>4:
            torch.set_num_threads(2)
        model,stats = _model(f,arm,ep)
        d = features.outer_ir()
        sp = d['species'][z['i']]
        assert np.all(d['fold'][z['i']]==f)
        if role=='cal':
            assert np.all(d['half'][z['i']]!=h)
        saved = dict(i=z['i'],c=z['c'],legal=x['action_legal'],epoch=ep,
                     arm=arm,fold=f,role=role,point=p,half=h)
        for label,kind,rep in labels:
            if kind:
                feat,moved = learn.permuted(x,z['c'],sp,kind,rep,f=f)
                saved[label+'_by_expert'] = moved
            else:
                feat = x
            start = time.perf_counter()
            net_inputs,_ = learn.transform(feat,'cpu',stats)
            pred = learn._predict(model,net_inputs)
            saved[label+'_seconds'] = time.perf_counter()-start
            assert pred['S'].shape==(len(sp),7)
            saved[label] = pred['S']
            if not kind:
                saved.update(S_op=pred['S_op'],R=pred['R'])
        base.write(path,**saved)
    return {name:(saved[name],saved[name+'_by_expert'].any(1) if kind else None)
            for name,kind,_ in labels}
