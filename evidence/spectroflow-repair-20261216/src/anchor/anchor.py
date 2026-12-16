"""Prediction-only Smooth parent, fallback, and anchored line rendering for bc5a4c9.

Use the eight uncollapsed spectra with order Q1,Q2,R,P,R2,G7,D,R1.
Only NumPy and SciPy are required. No reference positions, target masks or labels.
"""
import numpy as np
from scipy.signal import find_peaks

AXIS = np.arange(180., 1430., 2.)
_T = .10


def _sig(z):
    return 1. / (1. + np.exp(-np.clip(z, -50., 50.)))


def smooth_base(x, mask, bases, risk):
    """Single row or batch. risk = context[..., 0], not the two-column context."""
    x, mask = np.asarray(x), np.asarray(mask, bool)
    bases, risk = np.asarray(bases), np.asarray(risk)
    shape = x.shape[:-1]
    if (x.shape != shape + (1814,) or mask.shape != x.shape or
            bases.shape != shape + (8, 625) or risk.shape != shape):
        raise ValueError('expected [...,1814], [...,1814], [...,8,625], [...]')
    if not (np.isfinite(x[mask]).all() and np.isfinite(risk).all() and np.isfinite(bases).all()):
        raise ValueError('nonfinite observed IR, risk or parent')
    out = np.empty(shape + (625,), np.float32)
    for idx in np.ndindex(shape):
        m, b, r = mask[idx], bases[idx], risk[idx]
        if not m.any():
            raise ValueError('no observed IR sample')
        tri = m[:-2] & m[1:-1] & m[2:]
        h = np.median(abs(np.diff(np.where(m, x[idx], 0.), 2)[tri])) if tri.any() else 1.
        c = m.mean()
        good = _sig((c-.95)/.018) * _sig((.008-h)/.002)
        mid = _sig((c-.80)/.018) * _sig((.95-c)/.018) * _sig((r-.25)/.05) * _sig((.75-r)/.05)
        out[idx] = good*b[5] + (1-good)*(mid*b[4]+(1-mid)*b[3])
    return out


def fallback_d(released, parent, expert_d, smooth, *, a_add, b_changed):
    """Diagnostic only. Exact equality catches Q1/R aliases. Returns (output, gate)."""
    y, p, d, s = [np.asarray(v, np.float32) for v in (released, parent, expert_d, smooth)]
    flags = [np.asarray(v) for v in (a_add, b_changed)]
    if (not y.ndim or y.shape[-1] != 625 or any(v.shape != y.shape for v in (p, d, s))
            or any(v.shape != y.shape[:-1] or not np.isin(v,[0,1]).all() for v in flags)):
        raise ValueError('expect 4 aligned [...,625] spectra and 2 aligned [...] flags')
    if not all(np.isfinite(v).all() for v in (y,p,d,s)):
        raise ValueError('nonfinite spectra')
    no_edit = ~(flags[0].astype(bool) | flags[1].astype(bool))
    gate = no_edit & (p == d).all(-1) & (y == p).all(-1) & (d.max(-1) < _T)
    return np.where(gate[...,None], s, y), gate


def peak_indices(y):
    """Full-axis prominence 0.10, minimum spacing 4 bins, stable ties."""
    y = np.asarray(y, np.float32)
    if y.shape != (625,) or not np.isfinite(y).all():
        raise ValueError('expected finite 625-bin spectrum')
    ix = find_peaks(y, prominence=_T)[0]
    if ix.size < 2 or np.min(np.diff(ix)) >= 4:
        return ix
    blocked = np.zeros(625, bool)
    keep = np.zeros(ix.size, bool)
    for k in np.argsort(-y[ix], kind='stable'):
        j = ix[k]
        if not blocked[j]:
            keep[k] = True
            blocked[max(0, j-3):j+4] = True
    return ix[keep]


def _line(anchor, mu, width, height, old):
    if not np.isfinite([mu,width,height]).all() or not 180 <= mu <= 1428 or width<=0 or height<=0:
        return None
    z = np.abs((AXIS-float(mu))/float(width))
    k = (.4/(1+4*z*z)+.6*np.exp(-4*np.log(2.)*z*z)) * (.5+.5*np.cos(np.pi*np.clip(z-2.,0.,1.)))
    k /= max(k.sum(),1.e-20)
    if not k.max()>0:
        return None
    y = (anchor + height*k/k.max()).astype(np.float32)
    new = set(peak_indices(y))
    if len(new) != len(old)+1 or not old < new:
        return None
    detected = AXIS[next(iter(new-old))]
    return (y, float(detected)) if abs(detected-mu)<=8 else None


def render_line(anchor, mu, width, height, cap):
    """Recompute on THIS parent. mu is actual shifted center in cm⁻¹. None means illegal."""
    a = np.asarray(anchor,np.float32)
    if not np.isfinite(cap) or cap<=0 or height>cap:
        return None
    return _line(a,mu,width,height,set(peak_indices(a)))


def templates(anchor, mu, width, valid, cap):
    """One row. Same return convention as candidates.templates. cap is the fitted scalar amp."""
    a = np.asarray(anchor,np.float32)
    mu,width,valid = np.asarray(mu),np.asarray(width),np.asarray(valid,bool)
    if mu.ndim!=1 or mu.shape!=width.shape or mu.shape!=valid.shape or np.ndim(cap) or not np.isfinite(cap) or cap<=0:
        raise ValueError('expected [K] centers, widths, eligibility and positive scalar amp')
    old = set(peak_indices(a))
    out, height, pos = {}, np.zeros(mu.shape,float), np.zeros(mu.shape,np.float32)
    for k in np.flatnonzero(valid):
        for level in (.12,.18):
            h = min(float(cap),level)
            test = _line(a,mu[k],width[k],h,old)
            if test is not None:
                out[k], pos[k] = test
                height[k] = h
                break
    return out, height, pos


def weak_shift(bases, detected):
    """Stage B physical projection in cm⁻¹, from original D, R1 and R2 only."""
    b = np.asarray(bases)
    if b.shape != (8,625) or not 180<=detected<=1428:
        raise ValueError('expected original eight parents and legal detected position')
    dx, wt = [], []
    for slot in (6,7,4):
        ix, meta = find_peaks(b[slot], prominence=0.)
        shift = AXIS[ix]-detected
        p = meta['prominences']
        valid = np.flatnonzero((abs(shift)<=8) & (p>0.) & (p<.10))
        if len(valid):
            q = valid[p[valid].argmax()]
            dx.append(shift[q])
            wt.append(p[q])
    return float(np.average(dx,weights=wt)) if dx else 0.
