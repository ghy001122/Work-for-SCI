"""Small adapters for PhyEx v2. Only NumPy required. Never load query labels here."""
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
import importlib.util
import numpy as np

def v2_selection():
    """Upstream also imports an unrelated selection module. Load ours under its own name."""
    path=Path(__file__).resolve().parents[1]/'kit/selection.py'
    spec=importlib.util.spec_from_file_location('phyex_v2_selection',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def distance_percentile(dist, reference_d):
    """Frozen PhysRoute publish.risks column 0. Supply the legally scoped sorted d distribution."""
    x=np.asarray(dist,dtype=float)
    a=np.asarray(reference_d,dtype=float)
    if x.ndim!=2 or x.shape[1]!=3:raise ValueError('expect expert dist [N,3]')
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or (np.diff(a)<0).any():
        raise ValueError('missing or invalid scoped distance reference')
    x=x[:,0]
    rank=(np.searchsorted(a,x)+np.searchsorted(a,x,side='right'))/(2*len(a))
    return np.where(np.isfinite(x),rank,1.)

def release_point(fold_mode,calibrated=None):
    """Use for the selected neural system only. Independent controls use their own calibration."""
    if fold_mode=='base':return dict(mode='base',tau=np.inf)
    if fold_mode not in ('first_only','refit') or calibrated is None:raise ValueError('bad fold mode')
    mode=calibrated['mode']
    if mode=='base':return dict(mode='base',tau=np.inf)
    tau=float(calibrated['tau'])
    if mode!='cascade' or np.isnan(tau) or tau==-np.inf:raise ValueError('invalid locked threshold')
    if fold_mode=='first_only' and tau!=np.inf:raise ValueError('first_only requires disabled head')
    return dict(mode=mode,tau=tau)

def row_weights(samples,species,conditions,species_counts):
    """Supply deduplicated complete specimen groups. Counts are unique specimens over the role."""
    if not len(samples)==len(species)==len(conditions):raise ValueError('row mismatch')
    n=Counter(zip(samples,conditions))
    coeff=(.5,.125,.125,.125,.125)
    if any(c not in range(5) for c in conditions):raise ValueError('expected condition indices 0..4')
    return np.asarray([coeff[c]/(n[i,c]*species_counts[g]) for i,g,c in
        zip(samples,species,conditions)],dtype=np.float32)

def training_pairs(role,samples,conditions,identities):
    """Train/refit only. Inputs already remapped into current batch rows. Return None if empty."""
    if role not in ('train','refit'):raise ValueError('training identities only')
    if len(samples)!=len(conditions):raise ValueError('row mismatch')
    by=defaultdict(set)
    for (i,j),refs in identities.items():
        if not 0<=i<len(samples) or j<0:raise ValueError('invalid local index')
        for nu in refs:by[samples[i],nu].add((i,j))
    pairs=sorted({(a,b) for members in by.values() for a,b in combinations(sorted(members),2)
                  if conditions[a[0]]!=conditions[b[0]]})
    if not pairs:return None,None
    counts=Counter(samples[a[0]] for a,b in pairs)
    weights=[1/counts[samples[a[0]]] for a,b in pairs]
    return np.asarray(pairs,np.int64),np.asarray(weights,np.float32)
