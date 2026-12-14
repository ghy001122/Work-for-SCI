"""S3 prediction-side candidate, witness and feature cache. No scoring imports."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import sys
import json
from pathlib import Path
import torch
import numpy as np
import actions
import features

R = Path(__file__).resolve().parents[1]
C = R/'cache'
K = R/'configs'
OLD = features.OLD/'cache'
FIELDS = ('i','c','x','glob','bg','gain','cut','ys','sig','fill','support','donor',
          'legal','op','dist','amp','raw','terms','band','shift','mass','slope','effective')


def _menu(f):
    return json.loads((K/f'menu_lock{f}.json').read_text(encoding='utf-8-sig'))['menu_gate']


def _input(f,role,p,h):
    assert f in range(4) and p in (0,1)
    assert (role=='cal' and h in (0,1)) or (role=='formal' and h==-1)
    source = OLD/(f'pubcal{f}_{p}_{h}.npz' if role=='cal' else f'pub{f}_{p}.npz')
    with np.load(source,allow_pickle=False) as z:
        return {k:z[k] for k in FIELDS},source


def _check(z,f,role,p,h,source,key):
    d = features.outer_ir()
    base = features._base()
    group = base.scopes()[f'{f}/outer']
    q,r = np.asarray(group['query']),np.asarray(group['fit'])
    assert not set(d['species'][q]) & set(d['species'][r])
    if role=='cal':
        q = q[d['half'][q]!=h]
    i,c = z['i'],z['c']
    assert set(zip(i,c))=={(j,cond) for j in q for cond in range(5)}
    assert len(i)==len(q)*5
    assert len(set(d['species'][i]))==(11 if role=='cal' else 22)
    assert np.isin(z['donor'][z['legal']],r).all()
    dest = h if role=='cal' else d['half'][i].astype(int)
    assert np.array_equal(z['gain'],np.broadcast_to(d['gain'][f,p,dest],i.shape))
    assert np.array_equal(z['cut'],np.broadcast_to(d['cuts'][f,p,dest,0],i.shape))
    stream = features.STREAM[role]
    local = np.stack([base.log_channels(xx,mm)
        for xx,mm in zip(d['x'][stream,c,i],d['mask'][c,i])])
    # Platform-specific interpolation and derivative rounding: preserve the
    # archived values; mask/segment bits must still match exactly.
    err = abs(z['x']-local).max(axis=(0,2))
    assert err[2:].max()==0 and err[:2].max()<=1e-7,err
    base.js(K/f'{key}_roles.json',dict(fold=f,role=role,stream=stream,point=p,
        menu=_menu(f),destination_half=h if role=='cal' else d['half'][i],
        input=source.name,fields=FIELDS,library=group['library'],fit=r,query=q,
        query_species=d['species'][q],views=len(i),gain=z['gain'],cut=z['cut'],
        native_replay_max_abs=err))


def get(f,role,p,h=-1,enabled=None):
    """Return (old prediction-only fields, actions, votes, model features or None).

    New learning inputs are materialized only when enabled=True. All roles
    retain i and c keys, including cached votes and actions, and recheck when read.
    """
    z,source = _input(f,role,p,h)
    menu = _menu(f)
    if enabled is None:
        enabled = json.loads((K/f'lock{f}.json').read_text(encoding='utf-8-sig'))['menu']!='A3'
    key = f'{role}{f}_{p}_{h}'
    if not (K/f'{key}_roles.json').exists():
        _check(z,f,role,p,h,source,key)
    base = features._base()
    def cache(suffix,fn):
        path = C/f'{key}_{suffix}.npz'
        if path.exists():
            data = base.read(path)
            assert np.array_equal(data.pop('_i'),z['i']) and np.array_equal(data.pop('_c'),z['c'])
            assert data.pop('_menu').item()==menu
            return data
        data = fn()
        base.write(path,_i=z['i'],_c=z['c'],_menu=menu,**data)
        return data
    a = cache('actions',lambda:actions.generate(z))
    assert np.array_equal(a['G_y'][:,features.ZK],z['ys'])
    v = cache('votes',lambda:dict(v=features.votes(z,a,f,role,relative_only=False)))['v']
    x = None
    if enabled and menu!='A3':
        x = cache('features',lambda:features.build(z,a,f,role,menu,votes=v))
    return z,a,v,x


if __name__=='__main__':
    torch.set_num_threads(1)
    for f in map(int,sys.argv[1:]):
        lock = json.loads((K/f'lock{f}.json').read_text(encoding='utf-8-sig'))
        enabled = lock['menu']!='A3'
        assert not enabled or lock['menu']==_menu(f)
        for p in (0,1):
            for role,h in (('cal',0),('cal',1),('formal',-1)):
                if not enabled and role=='cal':
                    continue
                z,a,v,x = get(f,role,p,h,enabled)
                print(f,role,p,h,len(z['i']),_menu(f),a['relative'].sum(),
                      x['q'].shape if x else 'rules only',flush=True)
