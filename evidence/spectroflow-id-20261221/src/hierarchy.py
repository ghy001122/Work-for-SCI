"""Small-sample SUP proposal. One visible view at a time; no release quota.

The unit of the first head is a *view with a legal edit*. It predicts whether
any such edit saves a false peak without a known loss. Within positive views,
a second head estimates conditional safety and compares discordant candidates.
Loss, loss of the last hit and retrieval failure have separate supervision.
Risk scores are for nomination only. OOF calibration/acceptance of the actual
nominee belongs to the downstream policy and must also compete against K.
"""
from collections import Counter
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from scipy.optimize import brentq

import sup_effect as se
import sup_menu as sm
from optiqual_route import quality

MODES = ('full', 'no_ir', 'no_global', 'no_local', 'global_uniform')
HEADS = ('any_safe', 'safe_given_any_multi', 'lost', 'last_given_lost', 'flip')


def _weights(keys):
    """One unit per species, split among specimens, views, interventions."""
    edits = Counter(keys)
    views = Counter((s, i) for s, i, k in edits)
    owners = Counter(s for s, i in views)
    return np.asarray([1. / (owners[s] * views[s, i] * edits[s, i, k])
                       for s, i, k in keys])


def _groups(keys):
    groups = {}
    for j, key in enumerate(keys):
        groups.setdefault(key, []).append(j)
    return groups


@dataclass(frozen=True)
class _Head:
    mu: np.ndarray
    sd: np.ndarray
    coef: np.ndarray
    samples: np.ndarray  # row count, positive rows, species, discordant views

    def predict(self, x):
        z = np.clip((x - self.mu) / self.sd, -5., 5.)
        return expit(self.coef[0] + z @ self.coef[1:])


def _train(x, y, keys, rank=False):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.flatnonzero(np.isfinite(y))
    x, y, keys = x[ok], y[ok], [keys[i] for i in ok]
    n, d = x.shape
    m = len({s for s, _, _ in keys})
    w = _weights(keys)
    mu, sd, b = np.zeros(d), np.ones(d), np.zeros(d+1)
    if n:
        mu = (w / m) @ x
        sd = np.sqrt((w / m) @ ((x-mu)**2))
        sd[sd < 1.e-6] = 1.
        prior = (w @ y + .5) / (m + 1)
        b[0] = np.log(prior / (1.-prior))
    pairs, pair_keys = [], []
    if m >= 2 and np.unique(y).size > 1:
        z = np.c_[np.ones(n), np.clip((x-mu) / sd, -5., 5.)]
        if rank:
            for key, ids in _groups(keys).items():
                for i in ids:
                    if y[i]:
                        for j in ids:
                            if not y[j]:
                                pairs.append(z[i] - z[j])
                                pair_keys.append(key)
        # Each discordant pair is safe-first. Differences cancel the intercept
        # and shared view features. No artificial negatives from singleton views.
        if pairs:
            z = np.vstack((z, pairs))
            y = np.r_[y, np.ones(len(pairs))]
            w = np.r_[w, .5 * _weights(pair_keys)]
        # Fixed Gaussian shrinkage; keep the same prior across ablations.
        penalty = np.r_[0., np.full(d, d / 4.)]

        def objective(t):
            a = z @ t
            # Symmetric half-success / half-failure anchor on the intercept.
            value = (w @ (np.logaddexp(0., a) - y*a) + .5 * penalty @ (t*t)
                     + np.logaddexp(0., t[0]) - .5 * t[0])
            grad = z.T @ (w * (expit(a)-y)) + penalty*t
            grad[0] += expit(t[0]) - .5
            return value, grad

        opt = minimize(objective, b, jac=True, method='L-BFGS-B')
        if not opt.success:
            raise ArithmeticError(opt.message)
        b = opt.x
        # In-role calibration in the large only, no held-out data. The mean
        # marginal score is the species-balanced smoothed training prevalence.
        offset = z[:n, 1:] @ b[1:]
        b[0] = brentq(lambda t: w[:n] @ expit(offset + t) / m - prior,
                      -50. - np.max(offset), 50. - np.min(offset))
    return _Head(mu, sd, b, np.asarray([n, y[:n].sum(), m, len(set(pair_keys))], int))


def _arrays(x, global_x, local_x, mode, uniform_local):
    x, g, l = [np.asarray(a, float) for a in (x, global_x, local_x)]
    if (mode not in MODES or x.ndim != 2 or x.shape[1] != len(se.NAMES)
            or g.ndim != 2 or l.ndim != 2 or len(x) != len(g) or len(l) != len(x)
            or any(not np.isfinite(a).all() for a in (x, g, l))):
        raise ValueError('invalid SUP feature arrays or mode')
    if mode in ('no_ir', 'no_global'):
        g = np.zeros_like(g)
    if mode in ('no_ir','global_uniform'):
        uniform = np.zeros_like(l) if uniform_local is None else np.asarray(uniform_local, float)
        if uniform.shape != l.shape or not np.isfinite(uniform).all():
            raise ValueError('invalid uniform donor features')
        l = uniform
    if mode == 'no_local':
        l = np.zeros_like(l)
    return x, g, l


def _view(x, g):
    if not np.all(g == g[0]):
        raise ValueError('features must come from one view')
    # Candidate count, parent complexity, IR quality, weakest admissible peak.
    return np.r_[np.log1p(len(x)), x[:, [4, 7, 8]].mean(0), x[:, 0].min(), g[0]]


@dataclass(frozen=True)
class Model:
    mode: str
    heads: tuple
    dims: tuple

    def predict_arrays(self, x, global_x, local_x, uniform_local=None):
        """One view with ALL its legal SUP rows. Returns risk ordering and events."""
        x, g, l = _arrays(x, global_x, local_x, self.mode, uniform_local)
        if (g.shape[1], l.shape[1]) != self.dims:
            raise ValueError('wrong condition widths')
        if not len(x) or not self.heads[0].samples[0]:
            return np.empty(0), np.empty((0, 6))
        any_h, safe_h, loss_h, last_h, flip_h = self.heads
        a = any_h.predict(_view(x, g)[None])[0]
        z = np.c_[x, l, g]
        if len(x) == 1:
            conditional = np.ones(1)
        else:
            conditional = safe_h.predict(np.c_[x, l])
            # E[number safe | any safe] >= 1.
            conditional = conditional / max(1.e-12, min(1., conditional.sum()))
        lost = loss_h.predict(z)
        last = lost * last_h.predict(z)
        flip = flip_h.predict(z)
        observed = float(flip_h.samples[2] >= 2)
        # Independent loss estimates take priority over safety when inconsistent.
        # Preserve max(saved) <= P(any safe) <= sum(saved) after clipping.
        saved = np.minimum(a * conditional, 1. - lost)
        if observed:
            saved = np.minimum(saved, 1. - flip)
        a = min(a, saved.sum())
        info = np.c_[saved, lost, last, flip, np.full(len(x), a), np.full(len(x), observed)]
        keep = expit(2. * lost + last + observed * flip - saved)
        return keep, info

    def propose(self, pre):
        acts = sm.sup_pool(pre.parent)
        if not acts or not self.heads[0].samples[0]:
            return {}, {}
        keep, info = self.predict_arrays(*_inputs(pre, acts))
        return ({a.index: float(p) for a, p in zip(acts, keep)},
                {a.index: t for a, t in zip(acts, info)})

    def save(self, path):
        arrays = {'mode': self.mode, 'dims': self.dims, 'version': 1}
        for name, head in zip(HEADS, self.heads):
            for key, a in vars(head).items():
                arrays[name + '_' + key] = a
        with open(path, 'wb') as out:
            np.savez_compressed(out, **arrays)

    @classmethod
    def load(cls, path):
        return load(path)


def load(path):
    with np.load(path, allow_pickle=False) as a:
        mode, dims = str(a['mode'].item()), tuple(map(int, a['dims']))
        if mode not in MODES or len(dims) != 2 or min(dims) < 0 or int(a['version'].item()) != 1:
            raise ValueError('bad SUP checkpoint')
        g, l = dims
        widths = [5+g, len(se.NAMES)+l] + [len(se.NAMES)+g+l]*3
        heads = []
        for name, d in zip(HEADS, widths):
            h = _Head(*(a[name+'_'+key] for key in ('mu', 'sd', 'coef', 'samples')))
            if (h.mu.shape != (d,) or h.sd.shape != (d,) or h.coef.shape != (d+1,)
                    or h.samples.shape != (4,) or (h.sd <= 0).any()
                    or any(not np.isfinite(t).all() for t in vars(h).values())):
                raise ValueError('invalid SUP head')
            heads.append(h)
    return Model(mode, tuple(heads), dims)


def fit_arrays(x, global_x, local_x, y, species, sid, view, allowed, mode='full',
               uniform_local=None):
    """One row per legal edit. Audit adapter for already computed features."""
    x, g, l = _arrays(x, global_x, local_x, mode, uniform_local)
    n, y = len(x), np.asarray(y, float)
    if (y.shape != (n, 4) or any(len(t) != n for t in (species, sid, view))
            or not set(species) <= set(allowed) or not np.isin(y[:, :3], [0, 1]).all()
            or not np.isin(y[:, 3][~np.isnan(y[:, 3])], [0, 1]).all()
            or (y[:, 2] > y[:, 1]).any() or (y[:, 0] * y[:, 1]).any()
            or (y[:, 0] * (y[:, 3] == 1)).any()):
        raise ValueError('invalid SUP outcomes or out-of-role training data')
    keys = list(zip(species, sid, view))
    groups = _groups(keys)
    if len({i for _, i, _ in keys}) != len({(s, i) for s, i, _ in keys}):
        raise ValueError('ambiguous specimen owner')
    views = np.empty((len(groups), 5 + g.shape[1]))
    any_y = np.zeros(len(groups))
    cond = np.full(n, np.nan)
    for j, ids in enumerate(groups.values()):
        views[j] = _view(x[ids], g[ids])
        any_y[j] = y[ids, 0].max()
        if any_y[j] and len(ids) > 1:
            cond[ids] = y[ids, 0]
    z = np.c_[x, l, g]
    heads = (_train(views, any_y, list(groups)),
             _train(np.c_[x, l], cond, keys, rank=True),
             _train(z, y[:, 1], keys),
             _train(z, np.where(y[:, 1], y[:, 2], np.nan), keys),
             _train(z, y[:, 3], keys))
    return Model(mode, heads, (g.shape[1], l.shape[1]))


def _inputs(pre, actions):
    from donor_condition import GLOBAL_DIM, LOCAL_DIM
    pool = pre.pool
    h, c = quality(pool.inputs['ir'], pool.inputs['observed'])
    x = se.feature_rows(pre.parent, actions, getattr(pre, 'companion', None), h, c)
    cond = getattr(pre, 'condition', getattr(pool, 'condition', None))
    if cond is None:
        # Only raw synthetic pools lack the project bridge's condition marker.
        if hasattr(pool, 'condition'):
            raise ValueError('missing IR donor conditions from project bridge')
        return (x, np.zeros((len(x), GLOBAL_DIM)), np.zeros((len(x), LOCAL_DIM)),
                np.zeros((len(x), LOCAL_DIM)))
    n = len(pool.mu)
    g = np.asarray(cond.global_x, float)
    l, u = np.asarray(cond.local_x, float), np.asarray(cond.uniform_local, float)
    anchor_ids = np.flatnonzero(pool.keep)
    anchors = {int(pool.index[j]): j for j in anchor_ids}
    if (g.shape != (GLOBAL_DIM,) or l.shape != (n, LOCAL_DIM) or u.shape != l.shape
            or len(anchors) != len(anchor_ids) or any(a.index not in anchors for a in actions)):
        raise ValueError('invalid donor conditions or SUP anchor mapping')
    j = [anchors[a.index] for a in actions]
    return x, np.broadcast_to(g, (len(x), len(g))), l[j], u[j]


def fit(rows, allowed, mode='full'):
    """Role-level trainer. id/species/view only determine scope and weights."""
    from donor_condition import GLOBAL_DIM, LOCAL_DIM
    allowed, rows = set(allowed), list(rows)
    if (mode not in MODES or not {r.sp for r in rows} <= allowed
            or len({(r.sid, r.view) for r in rows}) != len(rows)
            or len({r.sid for r in rows}) != len({(r.sid, r.sp) for r in rows})):
        raise ValueError('bad SUP mode, repeated view, or out-of-scope training rows')
    blocks, sp, sid, view = [], [], [], []
    for row in rows:
        acts = sm.sup_pool(row.pre.parent)
        if not acts:
            continue
        if row.view != 0 and row.label.gallery is not None:
            raise ValueError('retrieval supervision outside clean training views')
        y = se.outcomes(row.pre.parent, acts, row.label)
        blocks.append((*_inputs(row.pre, acts), y))
        sp.extend([row.sp] * len(acts))
        sid.extend([row.sid] * len(acts))
        view.extend([row.view] * len(acts))
    if not blocks:
        blocks.append(tuple(np.empty((0, d)) for d in
                            (len(se.NAMES), GLOBAL_DIM, LOCAL_DIM, LOCAL_DIM, 4)))
    x, g, l, u, y = (np.vstack(v) for v in zip(*blocks))
    return fit_arrays(x, g, l, y, sp, sid, view, allowed, mode, u)


@dataclass(frozen=True)
class Split:
    """Global IR + uniform peak support nominates. Conditional votes inform approval."""
    selector: Model
    risk: Model

    @property
    def mode(self):return self.risk.mode
    @property
    def heads(self):return self.selector.heads

    def propose(self,pre):
        keep,base=self.selector.propose(pre)
        _,info=self.risk.propose(pre)
        if set(base)!=set(info):raise ValueError('unaligned SUP interventions')
        return keep,{k:np.r_[info[k],base[k]] for k in base}

    def save(self,path):
        self.selector.save(str(path)+'.selector.npz')
        self.risk.save(path)


def split_fit(rows,allowed,mode='full'):
    rows=list(rows)
    if mode not in ('full','no_ir'):raise ValueError('unknown split mode')
    risk=fit(rows,allowed,mode)
    select=fit(rows,allowed,'global_uniform') if mode=='full' else risk
    return Split(select,risk)


def split_load(path):
    r=load(path)
    s=load(str(path)+'.selector.npz')
    if (s.mode,r.mode) not in [('global_uniform','full'),('no_ir','no_ir')]:
        raise ValueError('wrong SUP model pair')
    return Split(s,r)
