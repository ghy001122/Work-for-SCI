"""Pack frozen label-free evidence; build section-aware supervision for fitting roles only.

No index, view name, mineral identity, target mask or fitted measurement is a feature.
All covariates use fixed physical scalings, independent of the set being predicted.
"""
from pathlib import Path
import sys, json, os
import numpy as np
from scipy.optimize import linear_sum_assignment

R = Path(__file__).resolve().parents[1]
C = R/'cache'
sys.path.insert(0, str(R.parent/'rpa-former-20261212/src/vendor'))
from physpec_bridge.geometry import RAMAN, peak_records, component_parts, Truth


def pack(key,z,m,native=None,stageB=False):
    """Single source for both methods. Do not inspect labels in this function."""
    n = len(z['i'])
    if native is None:
        with np.load(R.parent/'rpa-former-20261212/cache/inputs2026.npz', allow_pickle=False) as d:
            x = d['x'][z['stream'],z['c'],z['i']]
            mask = d['mask'][z['c'],z['i']].astype(bool)
    else:
        x,mask=native
    assert x.shape == (n,1814)
    fam = m['families'][...,[0,1,2,3,4,5,6,7,8,11]].astype('f')
    fam /= [1428,24,4,8,1,1,5,1,1,8]
    members = m['members'].astype('f')
    members[...,0] -= m['mu'][...,None]
    members /= [8,24,1,1,5,1,1,1,1,1,1,1,1,1]
    old = m['old'].astype('f')
    old /= [1428,5,24,1]
    rows = np.arange(n)
    chosen = z['donor'][rows,z['idx']]
    same = (m['donor']==chosen[:,None]) & (chosen[:,None]>=0)
    shared = np.concatenate([m['member_ok'],m['old_ok'][:,:,None]&same[:,None]],axis=1)
    # Only the donor incidence (not donor identity) reaches the relational bias.
    op = np.concatenate([z['op'].reshape(n,-1),z['legal'],np.eye(3)[z['idx']]],axis=1)
    op = np.arcsinh(np.nan_to_num(op,nan=0,posinf=0,neginf=0)).clip(-5,5)
    out = dict(x=np.where(mask,x,0),mask=mask, mu=m['mu'],w=m['w'],valid=m['valid'],
               hmax=np.asarray(m['hmax']).reshape(n,1),fam=fam,mem=members,
               m_ok=m['member_ok'],donor_y=np.where(m['donor_ym'],m['donor_y'],0),
               donor_m=m['donor_ym'],old=old,o_ok=m['old_ok'],shared=shared,
               op=op,anchor=z['anchor'],ys=z['ys'],support=z['support'])
    if stageB:
        from render import decompose
        out['parts']=decompose(z,m)
    for k,v in out.items():
        out[k] = np.asarray(v,dtype=bool if k in ('mask','valid','m_ok','donor_m','o_ok','shared','support') else 'f')
        assert np.isfinite(out[k]).all(), (key,k)
    assert (out['w'][out['valid']]>0).all()
    return out


def target_table(i,anchor):
    from roles import base
    t = base.truth(int(i))
    _,hits,_ = t.evaluate(anchor,details=True)
    truth = peak_records(t.y,t.mask,.10)
    parts = component_parts(t.y,t.mask,truth)
    actual = {a for a,b in hits}
    missing = []
    old = []
    for k,p in enumerate(truth):
        if RAMAN[p.index] in actual: continue
        l,r = next((l,r) for l,r,ix in t.sections if l<=p.index<r)
        reliable = (p.index-l>p.width/4 and r-1-p.index>p.width/4
                    and not any(abs(q.index-p.index)*2 < (p.width+q.width)/2
                                for q in truth if q.index!=p.index))
        missing.append((RAMAN[p.index],parts[k].sum(),reliable,RAMAN[l],RAMAN[r-1]))
    predicted = {b for a,b in hits}
    for p in peak_records(anchor,t.mask,.10):
        if RAMAN[p.index] in predicted:
            old.append((p.index,p.left,p.right))
    assert len(old)==len(hits)
    return t.y,t.mask,missing,old


def labels(key,z,m,a):
    """Only train/refit. Pair positives at a static centre first; update in fit after e2."""
    assert key.startswith(('train','refit'))
    tlist = [target_table(i,y) for i,y in zip(z['i'],a['anchor'])]
    n = len(tlist)
    nmiss = max([1]+[len(t[2]) for t in tlist])
    nold = max([1]+[len(t[3]) for t in tlist])
    target = np.zeros((n,nmiss,5),'f')
    old = np.zeros((n,nold,3),'int64')
    peak_mask = np.zeros((n,nold),bool)
    guard = np.zeros((n,625),bool)
    for row,(_,mask,miss,keep) in enumerate(tlist):
        if miss: target[row,:len(miss)] = miss
        if keep:
            old[row,:len(keep)] = keep
            peak_mask[row,:len(keep)] = True
            for p,l,r in keep:
                guard[row,max(p-4,0):p+5] = True
            guard[row] &= mask
    y = np.stack([x[0] for x in tlist]).astype('f')
    ym = np.stack([x[1] for x in tlist])
    mu = a['mu']
    # Never match across a missing interval. Segments use physical endpoints.
    p = np.rint((mu-180)/2).astype(int).clip(0,624)
    observed = np.take_along_axis(ym,p,axis=1) & a['valid']
    feasible = ((mu[:,:,None] >= target[:,None,:,3]) & (mu[:,:,None] <= target[:,None,:,4])
              & (abs(mu[:,:,None]-target[:,None,:,0])<=20) & observed[:,:,None])
    initial = np.zeros_like(mu,dtype=bool)
    area0 = m['families'][...,6]
    for r in range(n):
        cost = abs(mu[r,:,None]-target[r,None,:,0])/8 + .25*abs(
             np.log(area0[r,:,None]+1e-6)-np.log(target[r,None,:,1]+1e-6))
        jj,tt = linear_sum_assignment(np.where(feasible[r],cost,1e6))
        initial[r,jj[feasible[r,jj,tt]]] = True
    # Five views grouped by specimen; balance species without reusing labels as features.
    _,rev,count = np.unique(z['species'],return_inverse=True,return_counts=True)
    weight = n/(len(count)*count[rev])*np.where(z['c']==0,2.5,.625)
    assert abs(weight.mean()-1)<1e-5
    stats = dict(views=n, species=len(count),fit_proposals=int(observed.sum()),
                 misses=sum(len(t[2]) for t in tlist),no_static_edge=int(((target[...,0]>0)&~feasible.any(1)).sum()),
                 anchor_hits=int(peak_mask.sum()),positive=int(initial.sum()),
                 negative=int((observed&~initial).sum()),
                 hard_possible=int((observed&~initial&(m['member_ok'].sum(-1)>=2)).sum()))
    assert len(count)==(44 if key.startswith('train') else 66)
    print(key,stats,flush=True)
    (R/'logs'/f'{key}_supervision.json').write_text(json.dumps(stats,indent=2))
    return dict(y=y,ym=ym,observed=observed,feasible=feasible,target=target,
                initial=initial,old_peak=old,keep=peak_mask,guard=guard,
                weight=weight.astype('f'),i=z['i'].astype('int64'),c=z['c'].astype('int64'))


def suppression_labels(z,m,a):
    from roles import base
    label=np.zeros_like(m['old_ok'])
    available=np.zeros_like(label)
    for r,(i,anchor) in enumerate(zip(z['i'],z['anchor'])):
        tr=base.truth(int(i))
        _,hits,false=tr.evaluate(anchor,details=True)
        true={p for t,p in hits}
        for j in np.flatnonzero(m['old_ok'][r] & (a['parts'][r].sum(-1)>0)):
            mu=int(m['old'][r,j,0])
            k=(mu-180)//2
            lo,hi=np.where(a['parts'][r,j]>0)[0][[0,-1]]
            if mu in true: available[r,j]=True
            elif mu in false and k>=4 and k+4<625 and tr.mask[min(lo,k-4):max(hi,k+4)+1].all():
                available[r,j]=label[r,j]=True
    print('Supervised old peaks:',int(available.sum()),'suppress positives:',int(label.sum()),flush=True)
    return dict(sup_target=label,sup_mask=available)


def prepare(key):
    from roles import load
    import m1
    path = C/f'nn_{key}.npz'
    if path.exists(): return
    stageB=key.endswith('B')
    role=key.rstrip('B')
    z = load(role)
    m = m1.get(role,z)
    a = pack(role,z,m,stageB=stageB)
    if key.startswith(('train','refit')):
        a.update(labels(key,z,m,a))
        if stageB: a.update(suppression_labels(z,m,a))
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**a)
    os.replace(tmp,path)
    print(key,path,path.stat().st_size,flush=True)


if __name__=='__main__':
    for key in sys.argv[1:]: prepare(key)
