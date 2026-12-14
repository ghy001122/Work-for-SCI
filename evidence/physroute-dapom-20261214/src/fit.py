"""S2 role staging locally and single-trajectory fitting on the designated GPU.

prepare       F G7|H7                   # train 44, val 22
train         F G7|H7                   # six epochs, both arms
prepare-refit F G7|H7                   # out-of-scope candidates for 66 species
refit         F G7|H7 ATT_EPS MLP_EPS   # locked first N epochs, 0 means skip

Only train/val/refit NPZ files created here, learn.py and features.py are needed
on the GPU host. Validation labels, spectra, and the guard are kept local.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import argparse
import json
from pathlib import Path
import torch
import numpy as np
import features
import learn

R = Path(__file__).resolve().parents[1]
C = R/'cache'
K = R/'configs'
W = R/'checkpoints'


def save(path,**arrays):
    path.parent.mkdir(exist_ok=True,parents=True)
    assert not any(np.asarray(a).dtype.hasobject for a in arrays.values())
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as file:
        np.savez_compressed(file,**arrays)
    tmp.replace(path)


def record(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def _input(f,role):
    return C/f'fit{f}_{role}.npz'


def _load(f,menu,role):
    with np.load(_input(f,role),allow_pickle=False) as a:
        assert str(a['menu'])==menu and int(a['fold'])==f and str(a['role'])==role
        x = {key:a[key] for key in learn.MODEL_KEYS}
        assert len(a['i'])==len(x['x'])==len(a['c'])
        if role=='val':
            assert 'U' not in a
            return x
        return x,a['U'],a['i'],a['c'],a['species']


def prepare(f,menu,role):
    import stage
    if _input(f,role).is_file():
        _load(f,menu,role)
        print('reusing',_input(f,role),flush=True)
        return
    z,a,m = stage.load(f,role)
    i,c = z['i'],z['c']
    species = stage.corpus()['species'][i]
    n = len(np.unique(species))
    assert n=={'train':44,'val':22,'refit':66}[role]
    v = features.votes(z,a,f,role,relative_only=False)
    x = features.build(z,a,f,role,menu,votes=v)
    assert set(x)==set(learn.MODEL_KEYS)
    ids,_ = learn._target_weights(i,c,species)
    assert len(ids)*5==len(i)
    payload = dict(i=i,c=c,fold=f,role=role,menu=menu)
    if role!='val':
        u = learn.utilities(m[menu[0]+'_met'],x,c,species)
        assert np.array_equal(np.isfinite(u),x['action_legal'])
        assert np.nanmax(np.abs(u[np.arange(len(i)),features.ZK[x['ref']]]))==0
        payload.update(U=u,species=species.astype(str))
    save(_input(f,role),**payload,**x)
    witness = np.isfinite(v[...,0]).all(2)
    print(role,f,menu,'species',n,'actions',x['action_legal'].sum(0),
          'P/Q coverage',witness.sum(0),'n_features',x['q'].shape[-1],flush=True)


def run(f,menu,mode,epochs):
    assert torch.cuda.is_available() and mode in ('train','refit')
    is_inner = mode=='train'
    train = _load(f,menu,mode)
    val = _load(f,menu,'val') if is_inner else None
    scores = {}
    prefix = 'fit' if is_inner else 'refit'
    history = {}
    for graph,steps in zip(('att','mlp'),epochs):
        history[graph] = []
        if not steps:
            continue
        name = f'f{f}_{graph}' + ('' if is_inner else '_final')
        for ep,s,log in learn.trajectory(train,graph,steps,W/name,val=val):
            log.update(fold=f,role=mode,menu=menu,path=Path(log['path']).relative_to(R).as_posix())
            history[graph].append(log)
            if s is not None:
                scores.update({f'{graph}_e{ep}_{key}':a for key,a in s.items()})
            record(K/f'{prefix}{f}_logs.json',history)
            print(mode,f,menu,graph,ep,'loss',log['loss'],'s_U',log['s_U'],
                  'secs',round(log['seconds'],3),flush=True)
    if is_inner:
        with np.load(_input(f,'val'),allow_pickle=False) as a:
            save(C/f'fit{f}_scores.npz',i=a['i'],c=a['c'],fold=f,menu=menu,**scores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['prepare','prepare-refit','train','refit'])
    ap.add_argument('fold',type=int,choices=range(4))
    ap.add_argument('menu',choices=['G7','H7'])
    ap.add_argument('epochs',nargs='*',type=int)
    args = ap.parse_args()
    if args.mode.startswith('prepare'):
        assert not args.epochs
        for role in (('train','val') if args.mode=='prepare' else ('refit',)):
            prepare(args.fold,args.menu,role)
    elif args.mode=='train':
        assert not args.epochs
        run(args.fold,args.menu,args.mode,(6,6))
    else:
        assert all(0<=e<=6 for e in args.epochs) and len(args.epochs)==2 and args.epochs[0]>0
        run(args.fold,args.menu,args.mode,args.epochs)


if __name__=='__main__':
    main()
