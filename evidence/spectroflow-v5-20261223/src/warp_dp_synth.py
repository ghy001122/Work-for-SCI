"""V5 ordered-coordinate warps and variable-cardinality spectral rendering.
Inference is target-free. Only shift_targets uses the training Raman target.
"""
import numpy as np
from scipy.signal import find_peaks, peak_prominences
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import gaussian_filter1d

AX = np.arange(180, 1430, 2)
N = len(AX)
STEPS = np.arange(-2, 3)  # points, NOT cm^-1


def _v(x, n=N):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (n,) or not np.isfinite(x).all():
        raise ValueError(f"expected a finite [{n}] vector")
    return x


def detect(x):
    """Fixed V4 order: prominence, descending height w/ leftmost tie, spacing."""
    x = np.asarray(x, float)
    picked = []
    for i in sorted(find_peaks(x, prominence=.10)[0], key=lambda i: (-x[i], i)):
        if all(abs(i-j) >= 4 for j in picked):
            picked.append(i)
    return np.asarray(sorted(picked), dtype=int)


def _reference(y, mask):
    ix = np.flatnonzero(np.asarray(mask, bool))
    return [(j, j[detect(y[j])]) for j in np.split(ix, np.flatnonzero(np.diff(ix) != 1)+1) if j.size]


def _match(yhat, tr):
    """Map reference index to predicted index within each measured segment."""
    hits, fp = {}, 0
    for ix, ref in tr:
        pred = ix[detect(yhat[ix])]
        d = abs(ref[:, None] - pred[None, :])
        rows, cols = linear_sum_assignment(np.where(d <= 4, d*.25, min(d.shape)+1.))
        valid = d[rows, cols] <= 4
        hits.update(zip(ref[rows[valid]], pred[cols[valid]]))
        fp += len(pred) - int(valid.sum())
    return hits, fp


def centers_dp(p, count_prob, fp_cost=.025, tail_mean=48.):
    """Exact count/spacing DP for an additive plug-in utility, not true macro-F1.

    Approximation A_i independent of H conditional on H>0; A_i impossible at H=0.
    Thus u_i(k)=p_i*E[2/(H+k)|H>0] - fp_cost*(1-p_i). For fixed k an
    affine increasing function of p_i. One triangular pass solves ALL feasible k.
    Input is a centre score vector. The last count bin stands for H>=48.
    """
    p = np.clip(_v(p), 0, 1)
    h = _v(count_prob, 49)
    if h.min() < 0 or h.sum() <= 0 or tail_mean < 48 or fp_cost < 0:
        raise ValueError("invalid count distribution, tail mean or FP penalty")
    h = h / h.sum()
    if h[1:].sum() <= 1e-12:
        return np.array([], dtype=int)
    q = np.minimum(p[1:-1], h[1:].sum())
    m = q.size
    limit = (m+3)//4
    # dp[j,i] best mass of j centers within the first i interior points.
    dp = np.full((limit+1, m+1), -np.inf)
    dp[0] = 0.
    for j in range(1, limit+1):
        i0 = 4*(j-1)
        take = q if j == 1 else q[i0:] + dp[j-1, i0-3:m-3]
        dp[j, i0+1:] = np.maximum.accumulate(take)
    k = np.arange(1, limit+1)
    n = np.r_[np.arange(1, 48), tail_mean]
    alpha = np.sum(2*(h[1:] / h[1:].sum())[None, :]/(k[:, None]+n[None, :]), axis=1)
    val = alpha*dp[1:, -1] - fp_cost*(k-dp[1:, -1])
    # Empty/empty has score 1. Ties favor fewer centers and then leftmost paths.
    best = int(np.argmax(np.r_[h[0], val]))
    selected, i = [], m
    for j in range(best, 0, -1):
        i = int(np.searchsorted(dp[j, :i+1], dp[j, i], side='left'))
        selected.append(i)  # i is also the physical array index (interior starts at 1)
        i = max(0, i-4)
    return np.asarray(selected[::-1], dtype=int)


def profile(center, width):
    """Discrete unit area on the retained grid, even at a truncated boundary."""
    if width <= 0 or not np.isfinite(width) or not 0 <= center < N:
        raise ValueError("invalid pseudo-Voigt parameters")
    r = np.abs(AX-AX[center]) / width
    taper = .5*(1+np.cos(np.pi*np.clip(r-2., 0., 1.)))
    v = (.6*np.exp(-np.log(2.)*r*r) + .4/(1.+r*r))*taper
    return v/(2.*v.sum())


def render(centers, area, width, background):
    a, w, bg = map(_v, (area, width, background))
    z = gaussian_filter1d(np.maximum(bg, 0.), 5., mode="nearest")
    for j in centers:
        z += max(0., a[j])*profile(j, w[j])
    return z


def _warp(s, src, dst):
    """Move detected peak coordinates, keeping endpoints and unedited centers fixed."""
    if np.array_equal(src, dst):
        return s.copy()
    if dst[0] < 1 or dst[-1] >= N-1 or np.any(np.diff(dst) < 4):
        return None
    xx = np.arange(N)
    u = np.interp(xx, np.r_[0,dst,N-1], np.r_[0,src,N-1])
    z = np.interp(u, xx, s)
    return z if np.array_equal(detect(z), dst) else None


def shift_targets(s, y, mask, lambda_fp=.25, gamma=.5):
    """TRAIN ONLY. Counterfactual utility and feasible action mask [625,5]."""
    s, y = _v(s), np.asarray(y, float)
    mask = np.asarray(mask, bool)
    if mask.shape != (N,) or y.shape != (N,) or not np.isfinite(y[mask]).all():
        raise ValueError("invalid training target")
    tr = _reference(y, mask)
    old, f = _match(s, tr)
    refs = [v for _, t in tr for v in t]
    highest = max(refs, key=lambda v: y[v], default=None)
    gain = np.zeros((N,5), np.float32)
    ok = np.zeros((N,5), bool)
    src = detect(s)
    # A destination crossing a measurement boundary has no observed supervision.
    segment = np.full(N, -1)
    for j, (ix, _) in enumerate(tr):
        segment[ix[1:-1]] = j
    for k, i in enumerate(src):
        if segment[i] < 0:
            continue
        ok[i,2] = True
        for t in (0,1,3,4):
            dst = src.copy()
            dst[k] += STEPS[t]
            if not 0 < dst[k] < N-1 or segment[dst[k]] != segment[i]:
                continue
            z = _warp(s, src, dst)
            if z is None:
                continue
            new, nf = _match(z, tr)
            lost_max = highest in old and highest not in new
            gain[i,t] = len(new)-len(old)-lambda_fp*(nf-f)-gamma*lost_max
            ok[i,t] = True
    return gain, ok


def micro_warp(s, p, reliability, shift_scores=None, shift_margin=.01):
    """Resolve interacting neighboring moves by a five-state ordered-chain DP."""
    src = detect(s)
    if not len(src):
        return s.copy()
    if shift_scores is not None:
        scores = np.asarray(shift_scores, float)
        if scores.shape != (N,5) or not np.isfinite(scores).all():
            raise ValueError("shift_scores must be finite [625,5]")
    options = src[:,None] + STEPS
    pos = options.clip(0,N-1)
    gain = p[pos]-p[src,None] if shift_scores is None else scores[src]-scores[src,2,None]
    r = np.minimum(reliability[src,None], reliability[pos])
    gain = r*gain - shift_margin - .05*(1.-r) - 1e-8*abs(STEPS)
    gain[:,2] = 0.
    gain[(options<1)|(options>=N-1)] = -np.inf
    # Exclude actions never individually feasible during training.
    gain[1:] = np.where(options[1:]-src[:-1,None]>=4, gain[1:], -np.inf)
    gain[:-1] = np.where(src[1:,None]-options[:-1]>=4, gain[:-1], -np.inf)
    gain[(gain<=0)&(STEPS[None,:]!=0)] = -np.inf
    back = np.zeros_like(options)
    for i in range(1,len(src)):
        legal = options[i,None,:]-options[i-1,:,None]>=4
        prev = np.where(legal, gain[i-1,:,None], -np.inf)
        back[i] = prev.argmax(axis=0)
        gain[i] += prev.max(axis=0)
    t = int(gain[-1].argmax())
    dst = src.copy()
    for i in range(len(src)-1,-1,-1):
        dst[i] = options[i,t]
        t = back[i,t]
    z = _warp(s,src,dst)
    return s.copy() if z is None else z


MAX_SOFTEN = .65
MAX_WEAK_PROMINENCE = .10 / (1. - MAX_SOFTEN)


def _calibrate(z,p,r,soften,min_conf):
    """Accept at most two isolated edits, rechecking against the last accepted spectrum."""
    if not (0 <= soften <= MAX_SOFTEN and 0 <= min_conf <= 1):
        raise ValueError("unsafe calibration")
    current = z.copy()
    if not soften:
        return current
    original = detect(current)
    if len(original) < 2:
        return current
    # Freeze eligibility before editing. A removal cannot make its neighbor eligible.
    top = current[original].max()
    peaks = original
    accepted = 0
    for i in original[np.argsort(p[original],kind="stable")]:
        if current[i] >= top or r[i] < .65 or p[i] >= min_conf:
            continue
        if np.count_nonzero(abs(original-i)<10) > 1:
            continue
        prom, left, right = peak_prominences(current,[i])
        if prom[0] > MAX_WEAK_PROMINENCE:
            continue
        radius = min(8, i-left[0], right[0]-i)
        if radius < 1:
            continue
        # Only touch the intended support. Protect even ties for the dominant peak.
        sl = slice(i-radius+1,i+radius)
        d = np.arange(1-radius,radius,dtype=float)/radius
        mod = (.5+.5*np.cos(np.pi*d))*prom[0]*soften
        y = current.copy()
        y[sl] = np.maximum(0.,current[sl]-mod)
        after = detect(y)
        others = peaks[peaks != i]
        if (np.array_equal(after[after != i],others) and
                np.array_equal(y[others],current[others])):
            current, peaks = y, after
            accepted += 1
            if accepted == 2:
                break
    return current


def blend_weight(route):
    """P(birth | warp or birth) from averaged class probabilities, then smooth."""
    q = np.asarray(route,dtype=np.float64)
    if (q.shape != (N,3) or not np.isfinite(q).all() or np.any(q < 0)
            or not np.allclose(q.sum(axis=1),1.,atol=1.e-5,rtol=0.)):
        raise ValueError("route must contain [625,3] probabilities for keep, warp, birth")
    den = q[:,1] + q[:,2]
    # Safe division avoids imposing a minimum birth weight. Degenerate keep-only
    # positions contribute zero to the blend; exact endpoints preserve duplicates.
    w = np.divide(q[:,2],den,out=np.zeros(N),where=den>1.e-8)
    return np.clip(gaussian_filter1d(w,3.),0.,1.)


def candidates(s,p,area,width,background,count_prob,reliability,shift_scores=None,*,
               route=None,no_birth=False,no_warp=False,fp_cost=.025,shift_margin=.01,
               soften=.40,min_conf=.25,tail_mean=48.):
    """Five complete spectra [5,625], not five individual peak edits.
    Order: S, warped, softly calibrated warp, synthesized, blended.
    route is required except in the no_birth ablation.
    With no_birth also mask indices 3 and 4 in the arbiter to avoid duplicate votes.
    """
    s = _v(s)
    p = np.clip(_v(p),0.,1.)
    r = np.clip(_v(reliability),0.,1.)
    if not (np.isfinite(shift_margin) and shift_margin>=0):
        raise ValueError("unsafe shift margin")
    warp = s.copy() if no_warp else micro_warp(s,p,r,shift_scores,shift_margin)
    cal = _calibrate(warp,p,r,soften,min_conf)
    if no_birth:
        return np.stack((s,warp,cal,s,s))
    centers = centers_dp(p,count_prob,fp_cost,tail_mean)
    new = render(centers,area,width,background)
    weight = blend_weight(route)
    blend = (1.-weight)*warp+weight*new
    return np.stack((s,warp,cal,new,blend))


try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:
    torch = None

if torch is not None:
    class ShiftHead(nn.Module):
        def __init__(self,width=48):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(width+19,width),nn.SiLU(),nn.Linear(width,5))
            nn.init.zeros_(self.net[-1].bias)

        def forward(self,hidden,p,reliability,s):
            def windows(a):
                return F.pad(a[:,None,:],(2,2),mode='replicate')[:,0].unfold(1,5,1)
            wp = windows(p)
            feat = torch.cat([hidden,wp,wp.diff(dim=-1),windows(reliability),windows(s)],dim=-1)
            raw = self.net(feat)
            return raw-raw[...,2:3]

    def shift_loss(scores,gain,valid):
        """Per-spectrum balanced robust regression on feasible moves only."""
        keep = valid.bool().clone()
        keep[...,2] = False
        weights = keep.float()*(1.+2.*gain.abs().clamp(max=1))
        err = F.smooth_l1_loss(scores.float(),gain.float(),reduction='none',beta=.25)
        sums = weights.sum(dim=(-2,-1))
        return ((err*weights).sum(dim=(-2,-1))/sums.clamp_min(1)).sum()/(sums>0).sum().clamp_min(1)
