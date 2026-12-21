"""Held-window donor support for a proposed SUP, never a target-catalog score.

Use only a role-authorized training library. The real candidate line and its
neighbourhood on S are masked before similarity estimation. One vote per
independent training species. Weak or missing evidence is separately encoded.
"""
import numpy as np

NAMES=('bank_prevalence','companion_prevalence','companion_excess','support_fraction')

def consensus(S,donor_y,donor_mask,donor_group,index,*,table=None):
    """Return four float features. Index is a sample index in [0,625).
    Members of the same donor species are given one vote using their
    best-supported visible cosine outside +/-24 cm^-1. The voted presence
    is computed once per species on the original, continuous donor windows.
    """
    if __package__:
        from . import wide_pool as wp
    else:
        import wide_pool as wp
    s=np.asarray(S,float)
    y=np.asarray(donor_y,float)
    mask=np.asarray(donor_mask)
    if (not isinstance(index,(int,np.integer)) or not 0<=index<625
        or s.shape!=(625,) or not np.isfinite(s).all() or (s<0).any()
        or y.ndim!=2 or y.shape[1]!=625 or mask.shape!=y.shape
        or not np.isin(mask,[0,1]).all()):
        raise ValueError('invalid spectrum, donor bank or candidate index')
    group=wp._groups(donor_group,len(y))
    mask=mask.astype(bool)
    if not len(y):return np.zeros(4)
    if not np.isfinite(y[mask]).all() or (y[mask]<0).any():
        raise ValueError('invalid observed donor values')
    y=np.where(mask,y,0.)
    observed=mask&(np.abs(np.arange(625)-int(index))>12)[None,:]
    # On a 2 cm^-1 grid even the endpoints at +/-24 are withheld.
    a=np.where(observed,s,0.)
    b=np.where(observed,y,0.)
    den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    valid=(observed.sum(1)>=32)&(den>1.e-12)
    if not valid.any():return np.zeros(4)
    cos=np.divide((a*b).sum(1),den,out=np.zeros(len(y)),where=valid)
    best=np.full(group.max()+1,-np.inf)
    np.maximum.at(best,group[valid],cos[valid])
    if table is None:
        raw=[wp._records(v,m) for v,m in zip(y,mask)]
        panel=wp._incidence(np.array([int(index)]),raw,mask,group,np.ones(len(y)))[0][0]
    else:
        if (not isinstance(table,wp.DonorTable) or not np.array_equal(table.mask,mask)
                or not np.array_equal(table.names,np.asarray(donor_group))
                or not np.array_equal(table.y,y)):
            raise ValueError('donor cache mismatch')
        panel=table.votes[int(index)]
    active=(panel!=0)&np.isfinite(best)
    if not active.any():return np.zeros(4)
    vote=(panel[active]>0).astype(float)
    w=np.exp((best[active]-best[active].max())/.1)
    w/=w.sum()
    p=vote.mean()
    cond=w@vote
    return np.array([p,cond,cond-p,1./((w@w)*len(best))])
