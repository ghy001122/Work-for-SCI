"""Masked field features for SpectroField-Former. Reproduce the historical L separately.
All arguments are already scoped to a single fitting or inference episode.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d as gauss, maximum_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
try:
    from .redetect import target, AX
except ImportError:
    from redetect import target, AX


def _raw(x, mask, width):
    x, m = np.asarray(x, float), np.asarray(mask, bool)
    if x.ndim != 2 or x.shape[1] != width or x.shape != m.shape or len(x)==0:
        raise ValueError(f"expected nonempty values and masks shaped [B,{width}]")
    if not np.isfinite(x[m]).all():
        raise ValueError("non-finite value on visible support")
    return np.where(m,x,0.), m


def _balance(labels, n):
    labels = np.asarray(labels)
    if labels.shape != (n,):
        raise ValueError("expected one training species per row")
    _, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return 1./counts[ids]


def _runs(m):
    edges = np.flatnonzero(np.diff(np.r_[0,m,0]))
    return [slice(a,b) for a,b in edges.reshape(-1,2)]


def _groups(m):
    keys, idx = np.unique(np.packbits(m,axis=1), axis=0, return_inverse=True)
    for g in range(len(keys)):
        rows = np.flatnonzero(idx==g)
        yield rows,m[rows[0]]


def _ir_filters(a):
    fine = gauss(a,4,axis=1)
    return fine, np.diff(fine,axis=1), fine-gauss(a,28,axis=1), gauss(a,12,axis=1)


def _norm(x):
    x = x-x.mean(1,keepdims=True)
    return x/np.maximum(1e-8,np.linalg.norm(x,axis=1,keepdims=True))


def _similarity(x, m, d, dm):
    """Length-weighted Pearson over common contiguous bands. No cross-gap pair."""
    sc = np.zeros((len(x),len(d),4))
    ok = np.zeros(sc.shape[:2], bool)
    dx = list(_groups(dm))
    for ix,mq in _groups(m):
        for jx,md in dx:
            out = np.zeros((len(ix),len(jx),4))
            size = 0
            for s in _runs(mq & md):
                n = s.stop-s.start
                if n < 4:
                    continue
                for c,(a,b) in enumerate(zip(_ir_filters(x[ix,s]), _ir_filters(d[jx,s]))):
                    out[:,:,c] += n*(_norm(a) @ _norm(b).T)
                size += n
            if size:
                sc[np.ix_(ix,jx)] = out/size
                ok[np.ix_(ix,jx)] = True
    return sc, ok


def _ir_local(x,m):
    rough = np.zeros(len(x))
    start = np.where(m.any(1),m.argmax(1),m.shape[1])
    f = np.zeros((len(x),625,7))
    coord = (AX-374)//2
    for rows, mask in _groups(m):
        diff = []
        for s in _runs(mask):
            a = x[rows,s]
            if s.stop-s.start>=3:
                diff.append(np.abs(np.diff(a,2,axis=1)))
            # Keep a margin from both ends of every contiguous segment.
            pos = np.flatnonzero((coord>=s.start+15)&(coord<s.stop-15))
            if not len(pos):
                continue
            cols = coord[pos]-s.start
            b = gauss(a,45,axis=1)
            for j,g in enumerate((3,12,35)):
                smooth = gauss(a,g,axis=1)
                z = (smooth-b)/(smooth.std(1,keepdims=True)+1e-6)
                f[rows[:,None],pos,2*j] = z[:,cols]
                f[rows[:,None],pos,2*j+1] = smooth[:,cols]
            f[rows[:,None],pos,6] = 1
        if diff:
            rough[rows] = np.median(np.concatenate(diff,1),1)/(x[rows][:,mask].std(1)+1e-6)
    return rough,start,f


def _raman(y,ym):
    pulse = np.zeros_like(y)
    field, height, fine, mid = [np.zeros_like(y) for _ in range(4)]
    for i in range(len(y)):
        for ix,p in target(y[i],ym[i]):
            pulse[i,p] = 1.
            d = pulse[i,ix]
            field[i,ix] = maximum_filter1d(d,9,mode='constant')
            height[i,ix] = maximum_filter1d(y[i,ix]*d,9,mode='constant')
            fine[i,ix] = gauss(d,1.6,mode='constant')*4.
            mid[i,ix] = gauss(d,4.5,mode='constant')*11.
    return field,height,fine,mid


def build_features(ir,mask,donor_ir,donor_mask,donor_y,donor_ym,donor_species,k=6):
    """Return a NumPy feed (42 channels) plus its top-K fixed-size padded donor bank.
    This function never accepts query species, target, regime, specimen ID or gallery.
    The caller must split the training pool by species BEFORE constructing this episode.
    """
    if not isinstance(k,(int,np.integer)) or k<1:
        raise ValueError("K must be a positive integer")
    x,m = _raw(ir,mask,1814)
    d,dm = _raw(donor_ir,donor_mask,1814)
    y,ym = _raw(donor_y,donor_ym,625)
    if len(d)!=len(y):
        raise ValueError("donor IR and Raman banks differ in size")
    balance = _balance(donor_species,len(d))
    sc,ok = _similarity(x,m,d,dm)
    ok &= ym.any(1)[None,:]
    rough,start,local = _ir_local(x,m)
    sim = sc @ np.array([.40,.10,.25,.25])
    field,height,fine,mid = _raman(y,ym)
    def weights(metric,temp):
        u = np.where(ok,temp*metric + np.log(balance)[None,:],-np.inf)
        z = np.exp(u - np.where(ok.any(1,keepdims=True),u.max(1,keepdims=True),0.))
        return z/np.maximum(1.e-12,z.sum(1,keepdims=True))
    def broad(v):
        return np.broadcast_to(v,(len(x),625))
    f = []
    for a,t in [(sim,18),(sim,55),(sc[:,:,0],30),(sc[:,:,1],20),(sc[:,:,2],25),(sc[:,:,3],30)]:
        w = weights(a,t)
        mx = np.where(ok,a,-np.inf).max(1,keepdims=True)
        f.extend([w@field,w@height,w@mid,broad(np.where(np.isfinite(mx),mx,0.))])
    w = weights(sim,26)
    best = np.where(ok,sim,-np.inf).argmax(1)
    evidence = ok.any(1,keepdims=True)
    f.extend([w@fine,w@y,field[best]*evidence,mid[best]*evidence,height[best]*evidence,
              w@ym,broad(balance@field/balance.sum()),broad(w.max(1,keepdims=True)),
              broad(rough[:,None]),broad(start[:,None]/1814.),broad(AX/1428.)])
    features = np.concatenate([np.stack(f,-1),local],axis=2)
    rank = np.argsort(-w,axis=1,kind="stable")[:,:k]
    top = np.take_along_axis(w,rank,axis=1)
    extra = k-rank.shape[1]
    if extra:
        rank = np.pad(rank,((0,0),(0,extra)))
        top = np.pad(top,((0,0),(0,extra)))
    live = top[...,None]>0
    top /= np.maximum(top.sum(1,keepdims=True),1.e-12)
    return dict(ir=x.astype('float32'),mask=m,features=features.astype('float32'),
                donor_ir=(d[rank]*live).astype('float32'),donor_mask=dm[rank]&live,
                donor_raman=(y[rank]*live).astype('float32'),donor_weight=top.astype('float32'))


@dataclass
class LinearAnchor:
    scaler: StandardScaler
    model: LogisticRegression

    def transform(self, features):
        z = np.asarray(features,dtype='float32')
        if z.ndim!=3 or z.shape[1:]!=(625,42):
            raise ValueError("expected [B,625,42] features")
        x = self.scaler.transform(z.reshape(-1,42))
        logits = self.model.decision_function(x).reshape(z.shape[:2])
        logits = np.clip(logits,-np.log(99999.),np.log(99999.))
        return x.reshape(z.shape).astype('float32'), logits.astype('float32')


def fit_anchor(features,y,ym,species):
    """Invert training species frequencies, balance valid support and fit on all valid cells.
    Use only training-side, out-of-donor-species episodes. Do not mix outer-fold features.
    """
    z = np.asarray(features,dtype='float32')
    y,ym = _raw(y,ym,625)
    if z.shape != (len(y),625,42):
        raise ValueError("expected [B,625,42] features")
    if not ym.any(1).all():
        raise ValueError("exclude fully unmeasured training targets")
    h = _raman(y,ym)[0][ym].astype('int32')
    if len(np.unique(h))<2:
        raise ValueError("anchor fitting requires positive and negative event examples")
    row = _balance(species,len(y))/ym.sum(1)
    sw = np.broadcast_to(row[:,None],ym.shape)[ym]
    sw /= sw.mean()
    tx = z[ym]
    scaler = StandardScaler().fit(tx,sample_weight=sw)
    model = LogisticRegression(C=.03,max_iter=300,tol=1e-5)
    model.fit(scaler.transform(tx),h,sample_weight=sw)
    return LinearAnchor(scaler,model)
