"""Current-view IR retrieval from a role's authorized paired donor bank.

One bank per role. The query supplies one IR row, its observation mask and
detected Raman grid indices. No query Raman, specimen ID, fold, corruption
label or other view enters the matching or voting. Band boundaries, support
cut and score temperature are fixed, with no fitted feature transforms.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d

if __package__:
    from .wide_pool import AX, IR, _binary, _segments, _incidence
else:
    from wide_pool import AX, IR, _binary, _segments, _incidence

BANDS = ((374, 800), (800, 1500), (1500, 4002))  # half-open, cm^-1
_BAND_NAMES = ('low', 'mid', 'high')
_SLICES = (slice(None),) + tuple(slice(*IR.searchsorted(b)) for b in BANDS)
_TOP = 12
GLOBAL_NAMES = ('score1', 'score2', 'score3', 'score_gap', 'n_over_12',
                'ess_over_12', 'overlap', 'missing') + tuple(
                    k + '_missing' for k in _BAND_NAMES)
LOCAL_NAMES = ('species_rate', 'hit', 'height', 'known', 'dx_cm', 'mad_cm',
               'hit_given_known', 'height_given_known') + tuple(
                   k + '_' + v for k in _BAND_NAMES for v in ('hit', 'height', 'known'))
GLOBAL_DIM, LOCAL_DIM = len(GLOBAL_NAMES), len(LOCAL_NAMES)


@dataclass(frozen=True, eq=False)
class Condition:
    global_x: np.ndarray          # [GLOBAL_DIM], first four match legacy quality
    local_x: np.ndarray           # [len(pool.index), LOCAL_DIM], in pool order
    uniform_local: np.ndarray     # same layout, no query or donor IR used


def _visible(x, mask, shape):
    x = np.asarray(x, dtype=np.float64)
    m = _binary(mask, shape)
    if x.shape != shape or not np.isfinite(x[m]).all():
        raise ValueError('bad IR shape or nonfinite value on visible support')
    return np.where(m, x, 0.), m


def _scales(x, m):
    """Masked convolutions never bridge gaps or adjacent sub-bands.

    Reflect at a fully observed channel's outer boundaries as delta_inputs
    does. At mask interruptions renormalize on each observed run in isolation.
    The four convolutions are batched on rows with complete observations.
    """
    sigmas = (4, 32, 1, 9)
    full = m.all(axis=1)
    out = np.zeros((len(sigmas), *x.shape), dtype=float)
    if full.any():
        a = x[full]
        for k, sigma in enumerate(sigmas):
            out[k, full] = gaussian_filter1d(a, sigma, axis=-1)
    for j in np.flatnonzero(~full):
        for lo, hi in _segments(m[j]):
            a = x[j, lo:hi]
            ones = np.ones_like(a)
            for k, sigma in enumerate(sigmas):
                den = gaussian_filter1d(ones, sigma, mode='constant')
                out[k, j, lo:hi] = gaussian_filter1d(a, sigma, mode='constant') / den
    return np.stack([out[0], out[0] - out[1], out[2] - out[3]], axis=0)


def _similarity(q, qm, d, dm):
    """Masked, pairwise centered cosine. Reject scant/constant shared IR."""
    common = dm & qm
    count = common.sum(1)
    den = count.clip(1)
    valid = count >= max(32, int(np.ceil(.10 * len(qm))))
    score = np.zeros(len(dm))
    for k, w in enumerate((.32, .53, .15)):
        a, b = q[k, 0], d[k]
        # Avoid broadcasting [views,donors,1814] or reducing across queries.
        sa = np.einsum('di,i->d', common, a)
        sb = np.einsum('di,di->d', common, b)
        va = np.einsum('di,i->d', common, a*a) - sa*sa/den
        vb = np.einsum('di,di,di->d', common, b, b) - sb*sb/den
        cov = np.einsum('di,i,di->d', common, a, b) - sa*sb/den
        usable = (va > 1.e-12 * den) & (vb > 1.e-12 * den)
        if k == 0:
            valid &= usable
        corr = cov / np.sqrt((va * vb).clip(1.e-7))
        score += w * np.where(usable, np.clip(corr, -1., 1.), 0.)
    return np.where(valid, score, -np.inf), count / len(qm)


def _rank(scores, groups):
    """Highest-scoring specimen per eligible species, stable fit-order ties."""
    seen, rows = set(), []
    for j in np.argsort(-scores, kind='stable'):
        if not np.isfinite(scores[j]):
            break
        if groups[j] not in seen:
            seen.add(groups[j])
            rows.append(j)
            if len(rows) == _TOP:
                break
    ids = np.asarray(rows, int)
    if not rows:
        return ids, np.empty(0)
    weight = np.exp(16. * (scores[ids] - scores[ids[0]]))
    return ids, weight / weight.sum()


def _offsets(table, per_specimen):
    """Strongest observed peak within +/-8 cm^-1, lower index wins ties."""
    n = len(table.raw) if per_specimen else table.votes.shape[1]
    offsets = np.zeros((len(AX), n))
    best = np.zeros_like(offsets)
    for j, records in enumerate(table.raw):
        g = j if per_specimen else table.groups[j]
        mask = table.mask[j]
        segments = np.cumsum(~mask)
        for k, _, _, h in records:
            ix = np.arange(max(k-4, 0), min(k+5, len(AX)))
            ix = ix[mask[ix] & (segments[ix] == segments[k])]
            delta = AX[k] - AX[ix]
            win = (h > best[ix, g]) | ((h == best[ix, g]) & (delta < offsets[ix, g]))
            offsets[ix[win], g] = delta[win]
            best[ix[win], g] = h
    return offsets


def _divide(num, den):
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def _vote(votes, height, weight, offsets=None):
    # Explicit mass for unknown observations. A masked hole is not a negative.
    positive = ((votes > 0) * weight).sum(1)
    strength = height * weight
    mass = strength.sum(1)
    known = ((votes != 0) * weight).sum(1)
    basic = [positive, mass, known]
    if offsets is None:
        return basic
    dx = _divide((strength * offsets).sum(1), mass)
    mad = _divide((strength * np.abs(offsets - dx[:, None])).sum(1), mass)
    return basic + [dx, mad, _divide(positive, known), _divide(mass, known)]


class ConditionBank:
    """Memoize train-only IR transforms and unconditioned species evidence."""
    def __init__(self, table, ir, im):
        x, m = _visible(ir, im, (len(table.raw), len(IR)))
        self.groups = table.groups
        self.channels = [(_scales(x[:, sl], m[:, sl]), m[:, sl]) for sl in _SLICES]
        # Conditional: IR winners must vote with their own Raman data, never
        # with a stronger peak borrowed from another member of that species.
        self.votes, self.height, _ = _incidence(
            np.arange(len(AX)), table.raw, table.mask, np.arange(len(x)), np.ones(len(x)))
        self.shift = _offsets(table, True)
        # Uniform: all species, max observed peak within species, equal weights.
        # Only the train Raman table enters this counterfactual.
        g = table.votes.shape[1]
        equal = np.full(g, 1. / max(1, g))
        raw = _vote(table.votes, table.strength, equal, _offsets(table, False))
        self.uniform = np.column_stack([raw[-2]] + raw + raw[:3] * len(BANDS)).astype('f')

    def condition(self, ir, im, index):
        x, m = _visible(ir, im, IR.shape)
        index = np.asarray(index)
        if (index.ndim != 1 or index.dtype.kind not in 'iu'
                or (index < 0).any() or (index >= len(AX)).any()):
            raise ValueError('expected Raman grid indices in pool order')
        # Several line widths may share a detected peak. Score each grid
        # index once, then gather without changing the candidate order.
        grid, inverse = np.unique(index, return_inverse=True)
        local = self.uniform[grid].copy()
        quality = np.zeros(GLOBAL_DIM, dtype='f')
        for band, (sl, (d, dm)) in enumerate(zip(_SLICES, self.channels)):
            qm = m[sl]
            q = _scales(x[None, sl], qm[None])
            scores, overlap = _similarity(q, qm, d, dm)
            ids, weight = _rank(scores, self.groups)
            n = len(ids)
            if not n:
                quality[7 + band] = 1.
                continue  # pre-filled Raman-only control, including missing bands
            pair = np.ix_(grid, ids)
            if band == 0:
                quality[:min(n, 3)] = scores[ids[:3]]
                if n >= 2:
                    quality[3] = scores[ids[0]] - scores[ids[1]]
                quality[4:7] = n / _TOP, 1. / (weight @ weight * _TOP), weight @ overlap[ids]
                features = _vote(self.votes[pair], self.height[pair], weight, self.shift[pair])
                local[:, 1:8] = np.column_stack(features)
            else:
                j = 8 + 3 * (band-1)
                local[:, j:j+3] = np.column_stack(_vote(self.votes[pair], self.height[pair], weight))
        if not np.isfinite(local).all() or not np.isfinite(quality).all():
            raise ValueError('invalid conditioned evidence')
        return Condition(quality, local[inverse], self.uniform[index])
