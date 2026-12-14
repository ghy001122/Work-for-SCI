"""DAPOM §5. Prediction-only, unstandardized input. No label fields are copied.

Missing continuous entries are NaN until fit-only statistics are applied in learn.py.
The native IR provenance is used for SG and physical overlap, never a mapping
from the log-grid channels. All peak witnesses are from the actual donor library.
"""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parents[1]
OLD = HERE.parent / "physroute-former-20261213"
RPA = HERE.parent / "rpa-former-20261212"
EK = np.array([0,1,1,1,2,2,2])
ZK = np.array([0,1,4])
STREAM = dict(train=0, val=1, refit=0, cal=2, formal=3, full=0, external=-1)
SCOPES = dict(train=("nested1","nested2"), val=("inner0",),
              refit=("inner0","inner1","inner2"), cal=("outer",), formal=("outer",))


@lru_cache(None)
def _base():
    sys.path.append(str(OLD / 'src'))
    import experts, base
    return base


@lru_cache(None)
def outer_ir():
    # Compressed arrays are selected by name; y, ym and previous predictions
    # from this all-species archive are never loaded by the S3 feature entry.
    with np.load(RPA/'cache'/'inputs2026.npz',allow_pickle=False) as d:
        return {key:d[key] for key in ('x','mask','species','ids','fold','half','gain','cuts')}


def _outer_donors(f):
    d = outer_ir().copy()
    ix = np.asarray(_base().scopes()[f'{f}/outer']['fit'])
    assert np.all(d['fold'][ix]!=f)
    with np.load(RPA/'cache'/f'native_library_f{f}.npz',allow_pickle=False) as local:
        assert set(d['ids'][ix])==set(local['ids']) and len(ix)==len(local['ids'])
        order = {v:j for j,v in enumerate(local['ids'])}
        take = np.asarray([order[s] for s in d['ids'][ix]])
        assert np.array_equal(d['species'][ix],local['species'][take])
        d['y'] = np.full((len(d['ids']),625),np.nan,dtype='f')
        d['ym'] = np.zeros((len(d['ids']),625),bool)
        d['y'][ix] = local['raman'][take]
        d['ym'][ix] = local['mask'][take]
    return d


@lru_cache(None)
def _library(f, scope):
    """Load only ranking parameters. Never call scope/fit_all/fit_model."""
    base = _base()
    import front
    if (HERE / "cache" / "quality.npz").exists() and not (front.C / "quality.npz").exists():
        # Scope files and heads stay read-only in the original run. Front.C
        # also resolves libraries.npz, so don't globally redirect that path.
        old_c = front.C
        if not (HERE / 'cache' / 'libraries.npz').exists():
            front.oldlib(base.scopes()[f'{f}/{scope}']['library'])
        try:
            front.C = HERE / 'cache'
            front.quality()
            for v in range(3):
                front.geometry(v)
        finally:
            front.C = old_c
    if scope=='outer' and f<4:
        # Reuse the unmodified old shortlist/order while binding its constructor
        # to this fold's donor-only data rather than the mixed corpus.
        original = front.corpus
        try:
            front.corpus = lambda:_outer_donors(f)
            lib = front.getlib(f,scope)
        finally:
            front.corpus = original
    else:
        lib = front.getlib(f, scope)
    for v in (1,2):
        file = 'head_' + lib.scope['library'][:40] + f'_{v}.npz'
        path = next((p/file for p in (RPA/'checkpoints', OLD/'checkpoints', HERE/'checkpoints')
                     if (p/file).is_file()), None)
        if not path:
            raise FileNotFoundError(file)
        lib.ranks[v] = base.read(path)
    return lib


@lru_cache(None)
def _scope_map(f, role):
    scopes = _base().scopes()
    keys = [(a, 'outer') for a in range(4)] if role=='full' else [(f,s) for s in SCOPES[role]]
    mapping = {}
    for h,s in keys:
        for i in scopes[f'{h}/{s}']['query']:
            assert i not in mapping
            mapping[i] = (h,s)
    return mapping


@lru_cache(None)
def _other_donors(lib, stream, c, i, version, donor):
    # The recorded effective branch already reflects R1/R2 -> R0a fallback.
    v = 0 if version==3 else version
    assert v in (0,1,2)
    d = lib.d
    if stream>=0:
        assert d['species'][i] not in d['species'][lib.fit]
    sh = lib.shortlist(stream, c, i, v)
    pool = sh[0][lib.order(sh,v)]
    assert len(pool) and pool[0]==donor, (stream, c, i, v, pool, donor)
    assert set(pool)<=set(lib.fit) and len(np.unique(d['species'][pool]))==len(pool)
    return tuple(pool[1:4])


@lru_cache(None)
def _weak(lib, j):
    from physpec_bridge.geometry import peak_records
    mask = lib.d['ym'][j]
    ok = np.convolve(mask.astype(int), np.ones(9,int), 'same')==9
    hit = np.zeros(len(mask),bool)
    for p in peak_records(lib.d['y'][j], mask, .04):
        hit[max(p.index-4,0):p.index+5] = True
    return ok,hit


def votes(z,a,f,role,relative_only=True,lib=None):
    """[row, expert, P/Q, (v, covered area fraction, valid votes, mean support)].

    v is NaN for missing. Only strata with actual evidence enter its denominator.
    S1 may request only H7 relative branches. S2 evaluates all available P/Q.
    For external prediction pass the frozen full library with external_data set.
    """
    st = STREAM[role]
    out = np.zeros((len(z['i']),3,2,4), float)
    out[:,:,:,0] = np.nan
    active = a['relative'] if relative_only else (a['centres'][:,:,0]>=0)
    for row,k in zip(*np.nonzero(active & z['legal'])):
        i,c = int(z['i'][row]),int(z['c'][row])
        cur = lib if st<0 else _library(*_scope_map(f,role)[i])
        assert cur is not None
        others = _other_donors(cur,st,c,i,int(z['effective'][row,k]),int(z['donor'][row,k]))
        if not others:
            continue
        centres,area = a['centres'][row,k],a['areas'][row,k]
        n = int((centres>=0).sum())
        covered,hits = np.stack([_weak(cur,j) for j in others],axis=1)[:,:,centres[:n]]
        count = covered.sum(0)
        votes_g = (covered & hits).sum(0)/np.maximum(1,count)
        for group,ix in enumerate((slice(0,1),slice(1,n))):
            w = area[ix]
            if w.sum()<=0:
                continue
            evidence = w*(count[ix]>0)
            ratio = np.dot(evidence,votes_g[ix])/evidence.sum() if evidence.sum()>0 else np.nan
            out[row,k,group] = (ratio, evidence.sum()/w.sum(), count[ix].sum(),
                                np.dot(w,count[ix]/3.)/w.sum())
    return out


def _sg(x,m):
    from physpec_bridge.geometry import spans
    parts = []
    for l,r in spans(m):
        if r-l>=5:
            y = x[l:r].astype(float)
            parts.append(y-savgol_filter(y,5,2))
    if not parts:
        return np.nan
    scale = np.ptp(np.percentile(x[m], [5,95]))
    if scale<=1e-8:
        return np.nan
    res = np.concatenate(parts)
    return np.median(abs(res-np.median(res)))/(scale+1e-8)


def _native(z,role,lib):
    if role=='external':
        return (lib.external_data['x'][z['i']],lib.external_data['mask'][z['i']])
    d = outer_ir() if role in ('cal','formal','full') else _base().corpus()
    c,i = z['c'],z['i']
    return d['x'][STREAM[role],c,i],d['mask'][c,i]


def _old_inputs(z):
    # Keep the archived edge calculation. Rebuild the two anchor-dependent
    # channels and aux explicitly; cached edges must not skip this step.
    import core
    b = {k:z[k] for k in ('ys','sig','support','donor','legal','op')}
    core.decorate(b)
    ref = np.array([1,2,0])[b['legal'][:,[1,2,0]].argmax(1)]
    ref[~b['legal'].any(1)] = 0
    row = np.arange(len(ref))
    sig = b['sig']
    norm = np.linalg.norm(sig,axis=2)
    shape = sig/np.maximum(1e-7,norm[:,:,None])*(norm[:,:,None]>1e-7)
    b['can'][:,:,2] = sig-sig[row,ref,None]
    b['can'][:,:,3] = shape-shape[row,ref,None]
    l = np.log(norm+1e-7)
    b['aux'][:,:,0] = l-l[row,ref,None]
    b['aux'][:,:,2] = (norm[row,ref,None]<=1e-7)
    assert (b['can'][row,ref,2:4]==0).all() and (b['aux'][row,ref,0]==0).all()
    return dict(x=z['x'], glob=z['glob'], op=z['op'], legal=z['legal'], ref=ref,
                edge=b['edge'], can=b['can'], aux=b['aux'])


# This order is checkpointed with the fit-only means, denominators and counts.
GLOB = ['valid','visible','longest','rough','nseg','no_visible','rough_missing']
VOTES = [p+'_'+s for p in ('P','Q') for s in ('vote','coverage','n','support','missing')]
VOTES += ['vote_difference','vote_missing']
QUERY = GLOB + ['sg','sg_missing']
NAMES = ['zero','scalar','relative','sign','logrho','mA','mB','clip','legal']
NAMES += [p+'_'+s for p in ('N0','Na','dN','L1','area') for s in ('blind','L','H')]
NAMES += ['mismatch','empty0','empty','near0','near','area','SAM','scale_resid',
          'angle_missing','threshold_repro','support','ir_overlap','visible_delta',
          'no_delta','max_shift','mean_shift','at_min','at_max','no_match','fallback']
NAMES += VOTES + QUERY
FLAGS = {'zero','scalar','relative','sign','clip','legal','mismatch','empty0','empty',
         'angle_missing','threshold_repro','no_delta','at_min','at_max','no_match','fallback',
         'P_missing','Q_missing','vote_missing','no_visible','rough_missing','sg_missing'}


def _detect(y, masks):
    from physpec_bridge.geometry import segment_indices
    ix,prop = segment_indices(y,.10)
    return [int(m[ix].sum()) for m in masks], (
        float(np.min(prop['prominences'])-.10) if len(ix) else np.nan)


def build(z,a,f,role,menu,votes=None,lib=None):
    """Numpy model inputs (raw q + band weights + original zero-action features)."""
    _base()
    from physpec_bridge.geometry import RAMAN,IR
    assert menu in ('G7','H7')
    bank = menu[0]+'_'
    take = lambda k:a[bank+k]
    leg = take('legal') & z['legal'][:,EK]
    kinds = take('type')
    d = _old_inputs(z)
    x,m = _native(z,role,lib)
    assert x.shape==m.shape==(len(z['i']),1814)
    sg = np.array([_sg(xx,mm) for xx,mm in zip(x,m)])
    query = np.column_stack([z['glob'],sg,~np.isfinite(sg)])
    query[query[:,6]>0,3] = np.nan
    visible = np.zeros((len(x),625),bool)
    common = RAMAN>=IR[0]
    assert np.array_equal(RAMAN[common],IR[:common.sum()])
    visible[:,common] = m[:,:common.sum()]
    v = votes if votes is not None else _all_votes(z,a,f,role,relative_only=False,lib=lib)
    assert v.shape==(len(x),3,2,4)
    p,q = v[:,EK,0],v[:,EK,1]
    sign = np.array([0,0,-1,1,0,-1,1])
    contrast = np.where(kinds==2,(p[:,:,0]-q[:,:,0])*sign,np.nan)
    y0,y1 = z['ys'][:,EK].astype(float),take('y').astype(float)
    delta = y1-y0
    masks = [RAMAN<=374,(RAMAN>374)&(RAMAN<=850),RAMAN>850]
    area = np.stack([delta[:,:,t].sum(2) for t in masks],axis=-1)
    l1 = np.stack([np.abs(delta[:,:,t]).sum(2) for t in masks],axis=-1)
    den = l1.sum(2)
    band = l1[:,:,1:]
    band = np.divide(band,band.sum(2,keepdims=True),out=np.full_like(band,.5),
                     where=band.sum(2,keepdims=True)>0)
    n = np.empty((len(x),7,3),float)
    near = np.empty_like(den)
    for i in range(len(x)):
        for j in range(7):
            n[i,j],near[i,j] = _detect(y1[i,j],masks)
    k0 = ZK[EK]
    n0 = n[:,k0]
    norm0,norm1 = (np.linalg.norm(t,axis=2) for t in (y0,y1))
    valid = (norm0>0)&(norm1>0)
    scale = np.maximum(0,(y1*y0).sum(2)/np.maximum(norm0**2,1e-24))
    residual = np.linalg.norm(y1-scale[:,:,None]*y0,axis=2)
    sam = np.where(valid,np.arctan2(residual,scale*norm0),np.nan)
    ratio = np.where(valid,residual/np.maximum(norm1,1e-24),np.nan)
    support = z['support'][:,EK]
    overlap = (visible[:,None]&support).mean(2)
    visdelta = np.divide((np.abs(delta)*visible[:,None]).sum(2),den,
                         out=np.full_like(den,np.nan),where=den>0)
    op = z['op'][:,EK]
    values = np.concatenate([
        np.stack([kinds==0,kinds==1,kinds==2,np.broadcast_to(sign,den.shape),
                  take('logrho'),take('mA'),take('mB'),take('clip'),leg],2),
        n0,n,n-n0,l1,area,
        np.stack([take('changed'),n0.sum(2)==0,n.sum(2)==0,near[:,k0],near,delta.sum(2),
                  sam,ratio,~valid,take('own'),support.mean(2),overlap,visdelta,den==0,
                  op[:,:,:,6].max(2),op[:,:,:,7].mean(2),op[:,:,0,10],op[:,:,0,11],
                  op[:,:,:,15].all(2),op[:,:,0,16]],2),
        p,np.isnan(p[:,:,:1]),q,np.isnan(q[:,:,:1]),
        np.stack([contrast,~np.isfinite(contrast)],axis=-1),
        np.broadcast_to(query[:,None],(*den.shape,query.shape[1]))
    ],axis=-1).astype('f')
    assert values.shape==(*den.shape,len(NAMES)) and len(set(NAMES))==len(NAMES)
    d.update(q=values,band=band.astype('f'),action_legal=leg)
    return d


_all_votes = votes
