"""Visible-view ADD3 nomination conditional on the actual, frozen other slots.

No Labeler, species, specimen, view identifier, reference, or gallery enters
encode/predict. In fit, one block is one complete OOF competition. The caller
must enforce provenance, nested refits, and one block per specimen/view.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
if __package__:
    from . import sup_menu as sm
    from .donor_condition import GLOBAL_DIM, LOCAL_DIM
else:
    import sup_menu as sm
    from donor_condition import GLOBAL_DIM, LOCAL_DIM

HEADS = ('safe_gain', 'rescue', 'harm', 'contrast')
SEEDS = (2026, 2027, 2028)
_MODES = ('full', 'no_ir')
_HIDDEN = 24
DIM = 14 + 5*6 + GLOBAL_DIM + LOCAL_DIM + 7


def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1.e-12)


def _condition(pool, choices, mode):
    """Map by actual detection, never by rank. Flag pre-shift fallback.

    At a missing displaced grid point the source template's IR vote remains
    a template feature only. Encode the residual disagreement explicitly.
    """
    m = len(choices)
    cond = getattr(pool, 'condition', None)
    if cond is None:
        if hasattr(pool, 'condition'):
            raise ValueError('missing IR condition from bridge')
        return np.zeros((m, GLOBAL_DIM + LOCAL_DIM + 7))  # raw synthetic pools
    grid = np.asarray(pool.index)
    u = np.asarray(cond.uniform_local, float)
    if mode == 'no_ir':
        g, l = np.zeros(GLOBAL_DIM), u
    else:
        g, l = np.asarray(cond.global_x, float), np.asarray(cond.local_x, float)
    if (g.shape != (GLOBAL_DIM,) or grid.ndim != 1 or grid.dtype.kind not in 'iu'
            or (grid >= 625).any() or (grid < 0).any()
            or u.shape != (len(grid), LOCAL_DIM) or u.shape != l.shape
            or any(not np.isfinite(a).all() for a in (u, l, g))):
        raise ValueError('bad donor conditions')
    # The bank computes votes per grid bin. Duplicate widths must agree.
    unique, first, inv = np.unique(grid, return_index=True, return_inverse=True)
    if not np.array_equal(l, l[first][inv]) or not np.array_equal(u, u[first][inv]):
        raise ValueError('inconsistent votes at the same detected bin')
    by_cm = dict(zip(sm.AXIS[unique], first))
    source = np.array([q.template.detected for q in choices])
    actual = np.array([q.shifted.detected for q in choices])
    if not set(source) <= set(by_cm):
        raise ValueError('ADD template is not in the visible donor pool')
    src = np.array([by_cm[v] for v in source])
    ix = np.array([by_cm.get(v, j) for v, j in zip(actual, src)])
    exact = (sm.AXIS[grid[ix]] == actual)
    residual = (actual - source - l[src, 4]) / 8.
    return np.c_[np.broadcast_to(g, (m, GLOBAL_DIM)), l[ix],
                 exact, residual, np.abs(residual) * l[src, 1],
                 l[ix, 1] - u[ix, 1], l[ix, 2] - u[ix, 2],
                 l[ix, 6] - u[ix, 6], l[ix, 6] * g[0]]


def encode(pool, prefix, choices, mode='full'):
    """One row per remaining shifted Addition. Prefix is [K,T,SUP,A1,A2].

    Invalid non-K slots are zero. no_ir removes the conditional donor features
    of THIS head only. The existing generator and menu remain frozen.
    """
    p = np.asarray(prefix, float)
    if mode not in _MODES or p.shape != (5, 625) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('expected valid five-slot prefix and mode')
    choices = tuple(choices)
    n = len(choices)
    if not n:
        return np.empty((0, DIM))
    s = p[0]
    new = np.array([a.shifted.spectrum for a in choices], float)
    cm = np.array([a.shifted.detected for a in choices])
    idx = np.searchsorted(sm.AXIS, cm)
    if new.shape != (n, 625) or (idx >= 625).any() or not np.array_equal(cm, sm.AXIS[idx]):
        raise ValueError('invalid ADD detection')
    old = sm.peak_indices(s)
    delta = new - s
    norm = np.linalg.norm(delta, axis=1)
    unit = _unit(delta)
    # Absolute line geometry, posterior-independent physical edit and prior
    # score. This score is the frozen proposal score, never a slot ordinal.
    line = np.array([[a.line.width, a.line.height, a.line.score,
                      a.shift.step / 8., (a.shifted.detected - a.center)/8.,
                      (a.shifted.detected - a.template.detected)/8.] for a in choices])
    core = np.c_[(cm-180.)/1248., line, s[idx], new[np.arange(n), idx],
                 norm, _unit(new) @ _unit(p[:1])[0], np.full(n, s.max()),
                 np.full(n, np.log1p(len(old))), np.full(n, np.log1p(n))]
    slots = []
    for j, other in enumerate(p):
        if j and not other.any():
            slots.append(np.zeros((n, 6)))
            continue
        pk = old if j == 0 else sm.peak_indices(other)
        plus, minus = np.setdiff1d(pk, old), np.setdiff1d(old, pk)

        def distance(ix):
            if not len(ix):
                return np.full(n, 1250.)
            return np.abs(cm[:, None] - sm.AXIS[ix]).min(1)
        # Peaks within 16 cm^-1 can cover the same reference under ±8 matching.
        # These are continuous visible overlap cues, never a truth-based veto.
        change = other - s
        slots.append(np.c_[np.ones(n), np.log1p(distance(pk)),
                           np.exp(-distance(plus)/16.), np.exp(-distance(minus)/16.),
                           unit @ _unit(change[None])[0], change[idx]])
    x = np.column_stack([core, *slots, _condition(pool, choices, mode)])
    if x.shape != (n, DIM) or not np.isfinite(x).all():
        raise ValueError('invalid menu features')
    return x


def _weights(keys):
    count = Counter(keys)
    views = Counter((sp, sid) for sp, sid, _ in count)
    owners = Counter(sp for sp, sid in views)
    return np.array([1. / (owners[sp] * views[sp, sid] * count[sp, sid, v])
                     for sp, sid, v in keys])


def _features(x, mu, scale, projection):
    z = np.clip((x - mu) * scale, -5., 5.)
    return np.c_[z, np.tanh(z @ projection)]


@dataclass(frozen=True)
class Model:
    mu: np.ndarray
    scale: np.ndarray
    projection: np.ndarray
    beta: np.ndarray
    prior: np.ndarray
    samples: np.ndarray  # [rows, species, positive species, discordant views, active]

    def predict(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != len(self.mu) or not np.isfinite(x).all():
            raise ValueError('invalid ADD3 inputs')
        out = np.broadcast_to(self.prior, (len(x), 4)).copy()
        use = self.samples[:, 4].astype(bool)
        if not use.any():
            return out
        values = []
        for proj, beta in zip(self.projection, self.beta):
            z = _features(x, self.mu, self.scale, proj)
            a = z @ beta[1:] + beta[0]
            a[:, :3] = expit(a[:, :3])
            a[:, 3] = a[:, 3].clip(-1.45, 1.45)
            values.append(a)
        out[:, use] = np.mean(values, axis=0)[:, use]
        return out

    def save(self, path):
        with open(path, 'wb') as f:
            np.savez_compressed(f, version=1, **vars(self))

    @classmethod
    def load(cls, path):
        return load(path)


def load(path):
    with np.load(path, allow_pickle=False) as a:
        if int(a['version'].item()) != 1:
            raise ValueError('unknown nomination checkpoint version')
        model = Model(*(a[key] for key in Model.__annotations__))
    d = model.mu.size
    shapes = ((d,), (d,), (3, d, _HIDDEN), (3, 1+d+_HIDDEN, 4), (4,), (4, 5))
    if (not d or (model.scale < 0).any() or
            any(x.shape != shape or not np.isfinite(x).all()
                for x, shape in zip(vars(model).values(), shapes))):
        raise ValueError('invalid nomination checkpoint')
    return model


def score(pred):
    """Conservative overlap adjustment, not a calibrated joint probability.

    Keep uncentred scores even for a singleton. The downstream independent OOF
    arbiter still decides whether to release the nominee at all.
    """
    p = np.asarray(pred, float)
    if p.ndim != 2 or p.shape[1] != 4 or not np.isfinite(p).all():
        raise ValueError('invalid nomination scores')
    return np.maximum(p[:, 0], p[:, 1]) - p[:, 2] + .25*p[:, 3]


def fit(rows, allowed):
    """(species, specimen, x, y) per OOF view. Missing supervision is masked.

    Weighted ridge on absolute values plus, for binary heads, contrasts of
    positive vs negative candidate means within discordant views. Re-anchor
    sigmoid intercepts to weighted prevalence, without per-query centring.
    Inactive heads have no ranking effect. Missing heads have zero contribution.
    """
    allowed = set(allowed)
    keys, xx, yy, owners = [], [], [], {}
    d = None
    for v, (sp, sid, x, y) in enumerate(rows):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if (sp not in allowed or owners.setdefault(sid, sp) != sp or x.ndim != 2
                or not x.shape[1] or (d is not None and x.shape[1] != d)
                or y.shape != (len(x), 4) or not np.isfinite(x).all()
                or np.isinf(y).any() or not np.isin(y[:, :3][np.isfinite(y[:, :3])], [0,1]).all()
                or (np.abs(y[:, 3]) > 1.450001).any()):
            raise ValueError('out-of-role or invalid ADD3 outcomes')
        d = x.shape[1]
        use = np.isfinite(y).any(1)
        xx.append(x[use])
        yy.append(y[use])
        keys.extend([(sp, sid, v)] * int(use.sum()))
    d = d or DIM
    mu, scale = np.zeros(d), np.zeros(d)
    projection = np.stack([np.random.default_rng(s).standard_normal((d, _HIDDEN))
                           for s in SEEDS]) / np.sqrt(d)
    beta = np.zeros((len(SEEDS), 1+d+_HIDDEN, 4))
    prior, samples = np.zeros(4), np.zeros((4, 5), int)
    model = Model(mu, scale, projection, beta, prior, samples)
    if not keys:
        return model
    x, y = np.vstack(xx), np.vstack(yy)
    w = _weights(keys)
    w /= w.sum()
    mu[:] = w @ x
    sd = np.sqrt(w @ ((x - mu)**2))
    np.divide(1., sd, out=scale, where=sd > 1.e-6)
    heads = []
    for j in range(4):
        ids = np.flatnonzero(np.isfinite(y[:, j]))
        if not len(ids):
            continue
        kj = [keys[i] for i in ids]
        groups = {}
        for i, k in enumerate(kj):
            groups.setdefault(k, []).append(i)
        t, w = y[ids, j], _weights(kj)
        m = len({k[0] for k in kj})
        prior[j] = w @ t / w.sum()
        pos = len({k[0] for k, v in zip(kj, t) if v > 0})
        neg = len({k[0] for k, v in zip(kj, t) if v == 0})
        mixed = {k: np.asarray(i) for k, i in groups.items() if np.ptp(t[i]) > 0}
        active = (m >= 2 and np.ptp(t) > 1.e-10 and
                  (j == 3 or min(pos, neg) >= 2) and np.any(scale))
        samples[j] = (len(t), m, pos, len(mixed), active)
        if active:
            heads.append((j, ids, t, w, mixed))
    for h, proj in enumerate(projection):
        z = _features(x, mu, scale, proj)
        for j, ids, t, w, mixed in heads:
            a = z[ids]
            center = (w / w.sum()) @ a
            v = a - center
            lhs = v.T @ (w[:, None] * v)
            rhs = v.T @ (w * (t - prior[j]))
            if j < 3 and mixed:
                # Each discordant group contributes ONE comparison regardless
                # of the number of nearly identical positives or bad negatives.
                pairs = np.stack([a[i[t[i] == 1]].mean(0) - a[i[t[i] == 0]].mean(0)
                                  for i in mixed.values()])
                pw = .5 * _weights(list(mixed))
                lhs += pairs.T @ (pw[:, None] * pairs)
                rhs += pw @ pairs
            b = np.linalg.solve(lhs + .25 * len(rhs) * np.eye(len(rhs)), rhs)
            if j < 3:
                # Fixed slope mapping, re-centred on the in-role prevalence.
                b *= 4.
                offset = a @ b
                bias = brentq(lambda u: w @ expit(offset+u)/w.sum() - prior[j],
                              -64.-offset.max(), 64.-offset.min())
            else:
                bias = prior[j] - center @ b
            beta[h, :, j] = np.r_[bias, b]
    return model
