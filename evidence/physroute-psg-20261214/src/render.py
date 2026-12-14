"""PSG M3: same compact pseudo-Voigt kernels for learning & hard release.

All centres and FWHM are cm^-1. Area is discrete, *including* pi. Target
support never enters generation or the full-axis anchor veto.
"""
from pathlib import Path
import numpy as np

AX = np.arange(180., 1430., 2.)


def kernels(mu, width):
    m, w = np.broadcast_arrays(np.asarray(mu, float), np.asarray(width, float))
    valid = (m >= AX[0]) & (m <= AX[-1]) & (w > 0) & np.isfinite(w)
    z = abs((AX - np.where(valid, m, 0.)[..., None]) / np.where(valid, w, 1.)[..., None])
    taper = .5 + .5 * np.cos(np.pi * np.clip(z - 2., 0., 1.))
    v = (.4 / (1 + 4 * z**2) + .6 * np.exp((-4 * np.log(2.)) * z**2)) * taper
    v *= valid[..., None]
    return v / np.maximum(v.sum(axis=-1, keepdims=True), 1e-20)


def torch_kernels(mu, width):
    import torch
    ax = torch.arange(180., 1430., 2., device=mu.device, dtype=mu.dtype)
    valid = (mu >= 180.) & (mu <= 1428.) & (width > 0) & torch.isfinite(width)
    z = ((ax - torch.where(valid, mu, 0.)[..., None]) / torch.where(valid, width, 1.)[..., None]).abs()
    taper = .5 + .5 * torch.cos(torch.pi * (z - 2.).clamp(0., 1.))
    v = (.4 / (1 + 4 * z.square()) + .6 * torch.exp((-4 * np.log(2.)) * z.square())) * taper
    v = v * valid[..., None]
    return v / v.sum(-1, keepdim=True).clamp_min(1e-12)


def components(mu, width, area):
    return kernels(mu, width) * np.asarray(area, float)[..., None]


def decompose(z, m):
    """Bound the removable local parts by measured donor intensity only."""
    rows = np.arange(len(z['i']))
    ix = (rows, z['idx'])
    measured = np.where(z['support'][ix], z['sig'][ix].astype(float)-z['fill'][ix], 0.)
    measured = np.minimum(np.maximum(measured,0.), z['anchor'].astype(float))
    out = np.zeros((*m['old_ok'].shape,625),dtype=np.float32)
    for j,active in enumerate(m['old_ok']):
        if not active.any(): continue
        mu,_,w,p = m['old'][j,active].astype(float).T
        raw = kernels(mu,w)
        raw *= (p / np.maximum(raw.max(1),1e-12))[:,None]
        # Responsibilities share at most 100% of the nonnegative observed part.
        raw *= np.minimum(1., measured[j]/np.maximum(raw.sum(0),1e-20))
        out[j,active] = raw * (1.-2.e-6)
    assert (out >= 0.).all() and np.all(out.sum(1,dtype=float) <= measured + 1e-10)
    return out


def suppress(anchor, old, parts, prob, threshold):
    """Apply named old-peak veto exemptions only. All other protected centres
    must survive at the SAME grid locations before the addition stage."""
    prob=np.asarray(prob,float)
    y=np.array(anchor,float)
    active=old[:,0]>=180.
    accepted=np.zeros(len(old),bool)
    why=np.where(active,'below_tau','inactive').astype('<U20')
    named=np.flatnonzero(active & (prob>=threshold) & (prob>0))
    keep=set(peaks(y))
    for q in named[np.lexsort((named,old[named,0],-prob[named]))]:
        if parts[q].max()<=0.:
            why[q]='empty'
            continue
        trial=y-(.20*prob[q])*parts[q].astype(float)
        pivot=int(round((old[q,0]-180.)/2.))
        remain=keep-{pivot}
        if remain.issubset(set(peaks(trial))):
            accepted[q]=True
            why[q]='accepted'
            y=trial
            keep=remain
        else:why[q]='protect'
    assert np.isfinite(y).all() and y.min()>=-1e-9
    return y,accepted,why


def peaks(y):
    global _segment
    if '_segment' not in globals():
        # Original RPA geometry locally, exact gap-4 equivalent if dispatched alone.
        import sys
        vendor = Path(__file__).resolve().parents[2] / 'rpa-former-20261212/src/vendor'
        if vendor.exists():
            sys.path.insert(0, str(vendor))
            from physpec_bridge.geometry import segment_indices as _segment
        else:
            from scipy.signal import find_peaks
            def _segment(signal, threshold):
                ix = find_peaks(signal, prominence=threshold)[0]
                blocked = np.zeros(len(signal), bool)
                keep = np.zeros(len(ix), bool)
                for j in np.argsort(-signal[ix], kind='stable'):
                    k = ix[j]
                    if not blocked[k]:
                        keep[j] = True
                        blocked[max(0,k-3):k+4] = True
                return ix[keep], None
    return _segment(np.asarray(y, float), .1)[0]


def matches(a, b):
    i = j = n = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= 4:
            n += 1
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return n


def protected(old, y):
    return not len(old) or matches(old, peaks(y)) == len(old)


def prefix(anchor, mu, width, area, score, mask=None):
    """Threshold t selects ys[(score[order] >= t).sum()]. Rejected lines
    do not consume any anchor; acceptance and reasons indexed by original ID.
    """
    mu, width, area, score = [np.asarray(v, float) for v in (mu, width, area, score)]
    mask = np.ones(len(mu), bool) if mask is None else np.asarray(mask, bool)
    if not np.isfinite(np.array([mu[mask], width[mask], area[mask], score[mask]])).all():
        raise ValueError("nonfinite parameter on live candidate")
    if (area[mask] < 0).any():
        raise ValueError("negative effective area")
    active = np.flatnonzero(mask)
    order = active[np.lexsort((active, mu[active], -score[active]))]
    ys = np.empty((len(order) + 1, len(AX)), float)
    ys[0] = anchor
    accepted = np.zeros(len(mu), bool)
    reasons = np.full(len(mu), 'inactive', '<U20')
    old = peaks(anchor) if order.size else ()
    lines = components(mu[order], width[order], area[order])
    for t, j in enumerate(order):
        ys[t+1] = ys[t] + lines[t]
        if len(old) and np.min(abs(AX[old] - mu[j])) <= 1.:
            reasons[j] = 'merged'
        elif lines[t].max() <= 0.:
            reasons[j] = 'empty'
        elif not protected(old, ys[t+1]):
            reasons[j] = 'protect'
        else:
            accepted[j] = True
            reasons[j] = 'accepted'
        if not accepted[j]:
            ys[t+1] = ys[t]
    return order, ys, accepted, reasons


def release(anchor, mu, width, area, score, tau=-np.inf, mask=None):
    eligible = np.asarray(score) >= tau
    active = np.ones(len(mu), bool) if mask is None else np.asarray(mask, bool)
    _, ys, accepted, reasons = prefix(anchor, mu, width, area, score, active & eligible)
    reasons[active & ~eligible] = 'below_tau'
    return ys[-1], accepted, reasons


def score(truth, y):
    met, hits, false = truth.evaluate(y, details=True)
    nt = sum(len(x) for _, _, x in truth.sections)
    return np.array([met[0], met[1], nt - met[0], met[2]**.5]), dict(hits), list(map(int, false))


def check():
    y = np.zeros(625)
    k = kernels(680., 12.)
    a = .18 / k.max()
    assert abs(k.sum() - 1.) < 1e-10 and abs((a*k).max() - .18) < 1e-10
    b = release(y, [680.], [12.], [a], [.8], .5)[0]
    assert np.array_equal(peaks(b), [250])
    assert np.array_equal(release(b, [], [], [], [])[0], b)
    # Broad, high line washes out the existing weak one just outside its window.
    k2 = kernels(690., 16.)
    trial = b + k2*(.8/k2.max())
    protected_y, accepted, _ = release(b, [690.], [16.], [.8/k2.max()], [.9])
    assert not accepted.any() and np.array_equal(protected_y, b)
    return dict(height=float(b.max()), discrete_area=float(b.sum()), old=AX[peaks(b)].tolist(),
                trial=AX[peaks(trial)].tolist(), veto=not accepted.any(), zero_exact=True)


if __name__ == '__main__':
    print(check())
