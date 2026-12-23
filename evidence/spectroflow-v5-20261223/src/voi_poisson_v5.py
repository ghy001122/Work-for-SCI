"""V5 Phase B. Core reused from Work-for-SCI eacd9eb, src/voi_poisson.py. Train only on species-cross-fitted Phase A pairs.

Each TrainingQueue is ONE degradation queue. Its x mapping contains one vector
per visible feature. The feature extractor must independently certify ancestry:
raw numeric arrays cannot prove that an upstream predictor was out of fold.
Species/condition/paired outcomes never enter predict(). Use a single score at
all budgets. Final hard evaluation, tied cutoffs and paired species bootstrap
remain the responsibility of the original protocol.

The subset law follows the conditional Poisson construction in Meister et al.,
EMNLP 2021, https://aclanthology.org/2021.emnlp-main.52/. The additive species
utility recurrence, its reverse sweep and the supervision below are specific to
the present application. Only NumPy and SciPy are needed.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit, softmax, logsumexp


def _array(x, shape, name):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return x


def _ids(values, name):
    out = np.asarray(values, dtype=object)
    if out.ndim != 1 or not len(out) or any(
        v is None or not str(v).strip() or str(v).strip().lower() in {"nan", "none"}
        for v in out
    ):
        raise ValueError(f"empty or invalid {name}")
    return out.astype(str)


def _counts(x, n, name):
    x = _array(x, (n, 3), name)
    if np.any((x < 0) | (x != np.floor(x))) or (x[:, 0] > x[:, 2]).any():
        raise ValueError("counts require nonnegative integers and TP <= Nref")
    return x


@dataclass(frozen=True)
class Expected:
    f1: np.ndarray          # [number of budgets], species macro F1
    fp: np.ndarray          # [number of budgets], raw total FP
    grad_f1: np.ndarray     # [number of budgets, number of specimens]
    grad_fp: np.ndarray


class PoissonPanel:
    """Exact E[macro F1], E[total FP] and score Jacobians, one queue.

    before/after columns are TP, FP, Nref on the identical evaluation support.
    Enumerate subsets only WITHIN each species (at most five in the study).
    For testing larger panels an explicit limit protects against 2**n blowup.
    """
    def __init__(self, species, before, after):
        sp = _ids(species, "species")
        self.n = len(sp)
        a, b = (_counts(x, self.n, tag) for x, tag in
                [(before, "before"), (after, "after")])
        if not np.array_equal(a[:, 2], b[:, 2]):
            raise ValueError("Nref must be the same before and after restoration")
        self.groups = []
        names = np.unique(sp)
        for key in names:
            i = np.flatnonzero(sp == key)
            if len(i) > 12:
                raise ValueError("too many cases in a species for subset enumeration")
            A = ((np.arange(1 << len(i))[:, None] >> np.arange(len(i))) & 1).astype(float)
            j = A.sum(axis=1).astype(int)
            t, f, r = (a[i].sum(axis=0) + A @ (b[i] - a[i])).T
            den = t + f + r
            F = np.divide(2*t, den, out=np.ones_like(t), where=den != 0)
            # Species weights apply to F1, never to the raw FP budget.
            U = np.column_stack((F / len(names), f))
            self.groups.append((i, A, j, U, np.eye(len(i)+1)[j]))

    def evaluate(self, scores, budgets, temperature=1.0):
        z = _array(scores, (self.n,), "scores")
        K = np.asarray(budgets)
        if (K.ndim != 1 or K.size == 0 or K.dtype.kind not in "iu" or
                np.any(K < 0) or np.any(K > self.n)):
            raise ValueError("budgets must be integer counts in [0, n]")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive")
        z = (z-z.mean())/temperature
        if not np.isfinite(z).all():
            raise ValueError("score scale out of range")
        K = K.astype(int)
        cap = int(K.max())
        logZ = np.zeros(1)
        mean = np.zeros((1, 2))
        tape = []
        for i, A, j, U, indicator in self.groups:
            # Row d is conditioned on selecting d cases in the prefix.
            m = len(logZ)
            rows = min(cap+1, m+len(i))
            rem = np.arange(rows)[:, None] - j
            idx = np.clip(rem, 0, m-1)
            logits = logZ[idx] + A @ z[i]
            logits[(rem < 0) | (rem >= m)] = -np.inf
            logZ = logsumexp(logits, axis=1)
            q = np.exp(logits-logZ[:, None])
            value = U + mean[idx]
            mean = (q[:, :, None]*value).sum(axis=1)
            tape.append((m, i, A, U, indicator, q, value))
        final = mean[K]
        # Reverse sweep. p is the posterior mass of each prefix count,
        # tail is the corresponding unnormalised suffix reward. The score
        # gradient is Cov(U, 1{i is selected})/temperature.
        p = np.eye(len(mean))[K]
        tail = np.zeros(p.shape+(2,))
        J = np.zeros((len(K), 2, self.n))
        for m, i, A, U, indicator, q, value in reversed(tape):
            total = p @ (q[:, :, None]*value).reshape(len(q), -1)
            joint = total.reshape(len(K), -1, 2).transpose(0, 2, 1)
            joint += tail.transpose(0, 2, 1) @ q
            J[:, :, i] = (joint-final[:, :, None]*(p @ q)[:, None, :]) @ A / temperature
            qj = q @ indicator
            uj = (q @ (indicator[:, :, None]*U[:, None, :]).reshape(len(A), -1))
            uj = uj.reshape(len(q), -1, 2)
            old_p = np.zeros((len(K), m))
            old_t = np.zeros((len(K), m, 2))
            for j in range(min(len(i)+1, len(q))):
                length = min(m, len(q)-j)
                d = slice(j, j+length)
                old_p[:, :length] += p[:, d]*qj[d, j]
                old_t[:, :length] += tail[:, d]*qj[d, j, None] + p[:, d, None]*uj[d, j]
            p, tail = old_p, old_t
        return Expected(final[:, 0], final[:, 1], J[:, 0], J[:, 1])


# Public whitelist. Each column must be derived solely from current observations
# or predictions. Supply only legal columns, using exactly the same keys at test.
FEATURES = frozenset("""
ir_coverage ir_roughness ir_noise gap_position gap_fraction longest_gap
donor_distance donor_disagreement effective_support missing_spread
anchor_support weak_count peak_count k_risk top_margin top_entropy
sup_risk add_probability add_uncertainty shift_entropy candidate_count
route_confidence pred_empty pred_false pred_hit proposal_diversity
""".split())


def _matrix(features, keys=None):
    supplied = set(features)
    if not supplied or supplied-FEATURES or (keys is not None and set(keys) != supplied):
        raise ValueError("unknown, forbidden or inconsistent VOI feature keys")
    names = tuple(sorted(supplied)) if keys is None else keys
    x = [np.asarray(features[k], dtype=float) for k in names]
    if any(v.ndim != 1 or not np.isfinite(v).all() or v.size == 0 for v in x):
        raise ValueError("features must be finite vectors")
    return np.column_stack(x), names


@dataclass(frozen=True)
class TrainingQueue:
    """One complete paired OOF queue, one entry per specimen."""
    x: dict
    specimen: np.ndarray
    species: np.ndarray
    before: np.ndarray     # [n, 3] TP, FP, Nref
    after: np.ndarray      # [n, 3] TP, FP, Nref
    gained: np.ndarray     # new matched identities, not the net TP
    lost: np.ndarray       # lost identities, can co-occur with new matches


def _validated(queue, names):
    x, names = _matrix(queue.x, names)
    n = len(x)
    sp = _ids(queue.species, "species")
    sid = _ids(queue.specimen, "specimen")
    if len(sp) != n or len(sid) != n or len(set(sid)) != n:
        raise ValueError("require exactly one row per specimen per queue")
    a = _counts(queue.before, n, "before")
    b = _counts(queue.after, n, "after")
    g = _array(queue.gained, (n,), "gained")
    l = _array(queue.lost, (n,), "lost")
    if (np.any(a[:, 2] != b[:, 2]) or np.any(g-l != b[:, 0]-a[:, 0])
            or np.any(g < 0) or np.any(l < 0) or np.any(g != np.floor(g))
            or np.any(l != np.floor(l)) or np.any(l > a[:, 0])
            or np.any(a[:, 0]+g > a[:, 2])):
        raise ValueError("invalid paired identity labels or incompatible support")
    return (x, sp, a, b, g, l), dict(zip(sid, sp)), names


@dataclass(frozen=True)
class FrozenScale:
    """A training-only score transform. Never estimate it on the target queue."""
    center: float
    spread: float

    @classmethod
    def from_oof(cls, values):
        v = np.asarray(values, dtype=float)
        if v.ndim != 1 or not v.size or not np.isfinite(v).all():
            raise ValueError("invalid OOF score vector")
        return cls(float(v.mean()), float(v.std()))

    def transform(self, scores):
        v = np.asarray(scores, dtype=float)
        # No observed dispersion means no defensible cross-fold rank signal.
        return (v-self.center)/self.spread if self.spread > 1e-8 else np.zeros_like(v)


def _event_labels(a, b, g, l):
    t, f, _ = a.T
    r = b[:, 0]
    current = np.where(t > 0, 2, np.where(f > 0, 1, 0))
    transition = np.select([(t == 0) & (r > 0), (t == 0), (r == 0),
                            (r > t), (r < t)], [0, 1, 2, 3, 4], default=5)
    binary = np.column_stack((g > 0, l > 0)).astype(float)
    # Positive counts are 1 + excess, retained matches are shared by both ends.
    counts = np.column_stack((np.maximum(g-1, 0), np.maximum(l-1, 0),
                              t-l, f, b[:, 1]))
    return binary, counts, np.eye(3)[current], np.eye(6)[transition]


def _mean_parameters(o):
    return (expit(o[:, :2]), np.logaddexp(0.0, o[:, 2:7])+1e-8,
            softmax(o[:, 7:10], axis=1), softmax(o[:, 10:16], axis=1))


def _supervised_gradient(o, y):
    # BCE for incidence, Poisson deviance on positive excess counts and
    # always-observed count channels, CE for state and six transitions.
    p, mu, c, tr = _mean_parameters(o)
    binary, counts, current, transition = y
    dm = (1-counts/mu)*expit(o[:, 2:7])
    dm[:, :2] *= binary
    return np.column_stack((p-binary, 0.30*dm, 0.25*(c-current), 0.35*(tr-transition)))


def _rank_features(o):
    p, mu, c, tr = _mean_parameters(o)
    g, l = (p*(1+mu[:, :2])).T
    retained, fp0, fp1 = mu[:, 2:].T
    dt = g-l
    df = fp1-fp0
    # The support is unknown at inference. Neither true endpoint enters here.
    x = np.column_stack((p, g, l, df, retained, c, tr))
    events = dict(p_gain=p[:, 0], p_loss=p[:, 1], pred_gain=g, pred_loss=l,
                  pred_dt=dt, pred_dfp=df, pred_dn=dt+df,
                  pred_tp0=retained+l, pred_tp1=retained+g,
                  pred_fp0=fp0, pred_fp1=fp1, state=c, transition=tr)
    return x, events


def _adam(params, grads, ma, va, step, lr):
    for w, g, m, v in zip(params, grads, ma, va):
        m *= .9
        m += .1*g
        v *= .999
        v += .001*g*g
        w -= lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)


def _neural_head(x, labels, weights, seed, epochs, width):
    rng = np.random.default_rng(seed)
    params = [rng.normal(0, 1/np.sqrt(x.shape[1]), (x.shape[1], width)),
              np.zeros(width), rng.normal(0, .1, (width, 16)), np.zeros(16)]
    W, b, V, c = params
    ma = [np.zeros_like(w) for w in params]
    va = [np.zeros_like(w) for w in params]
    for step in range(1, epochs+1):
        h = np.tanh(x @ W+b)
        do = _supervised_gradient(h @ V+c, labels)*weights[:, None]
        dh = (do @ V.T)*(1-h*h)
        gradients = (x.T @ dh+.003*W, dh.sum(0), h.T @ do+.003*V, do.sum(0))
        _adam(params, gradients, ma, va, step, .02)
    return tuple(params)


def _predict_nn(x, head):
    W, b, V, c = head
    return np.tanh(x @ W+b) @ V+c


def _budgets(n):
    # Inner queues may be smaller than the final 160. Round to nearest case.
    return np.array([(n*p+50)//100 for p in (10, 25, 50)])


def _fit_core(parts, seed, epochs, width, rank_steps, temperature, fp_price):
    x, sp, a, b, g, l = [np.concatenate(z, axis=0) for z in zip(*parts)]
    center, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    _, inv, counts = np.unique(sp, return_inverse=True, return_counts=True)
    weights = 1/(counts[inv]*len(counts))
    x = (x-center)/scale
    head = _neural_head(x, _event_labels(a, b, g, l), weights, seed, epochs, width)
    features, _ = _rank_features(_predict_nn(x, head))
    # Warm-start with learned expected counts and gain incidence. Freeze the
    # hurdle network within this pass so ranking gradients cannot collapse it.
    prior = np.zeros(features.shape[1])
    prior[:5] = [.75, -.25, 1., -1., -1.]
    w = prior.copy()
    ma, va = [np.zeros_like(w)], [np.zeros_like(w)]
    panels = []
    offset = 0
    if rank_steps:
        for _, species, before, after, _, _ in parts:
            m = len(species)
            panel = PoissonPanel(species, before, after)
            ks = _budgets(m)
            rand = panel.evaluate(np.zeros(m), ks)
            panels.append((panel, features[offset:offset+m], ks, rand))
            offset += m
    # Optimise three expected species F1s, with a smooth FP penalty at 25%.
    # The original hard 10k-bootstrap upper bound still decides acceptance.
    bw = np.array([.25, .5, .25])
    for step in range(1, rank_steps+1):
        grad = np.zeros_like(w)
        for panel, f, ks, random in panels:
            temp = temperature*(1-.65*(step-1)/max(1, rank_steps-1))
            ex = panel.evaluate(f @ w, ks, temp)
            violation = (ex.fp[1]-random.fp[1])/panel.n
            df = fp_price*expit(violation/.02)*ex.grad_fp[1]/panel.n
            shortfall = .016-(ex.f1[1]-random.f1[1])
            ds = -expit(shortfall/.004)*ex.grad_f1[1]
            grad += f.T @ (-bw @ ex.grad_f1 + df + ds)
        grad = grad/len(panels)+.002*(w-prior)
        _adam([w], [grad], ma, va, step, .04)
    return center, scale, head, w, prior


def _raw(x, core):
    center, scale, head, w, prior = core
    feat, ev = _rank_features(_predict_nn((x-center)/scale, head))
    return feat @ w, feat @ prior, ev


@dataclass(frozen=True)
class VOIModel:
    keys: tuple
    core: tuple
    score_scale: FrozenScale
    prior_scale: FrozenScale

    def predict(self, features):
        """No grouping, post-restoration data or target-fold recentering."""
        x, _ = _matrix(features, self.keys)
        raw, prior, ev = _raw(x, self.core)
        return dict(score=self.score_scale.transform(raw), raw=raw,
                    supervised_only=self.prior_scale.transform(prior), **ev)


def fit_voi(queues, *, inner_group, train_species, heldout_species, seed=2026,
            epochs=60, width=12, rank_steps=12, temperature=0.5, fp_price=.2):
    """Fit one frozen outer-role seed, independently of the outer queue.

    inner_group maps each training species to a preassigned inner group. Each
    provisional model is refitted without one group, producing OOF raw scores
    to calibrate score location/scale. Never use these for performance claims.
    Hold upstream recipe/data provenance fixed by role outside this function.
    rank_steps=0 is an explicit supervised-only control.
    """
    if not all(isinstance(v, (int, np.integer)) for v in (epochs, width, rank_steps)):
        raise ValueError("epochs, width and rank_steps must be integer")
    if (epochs < 1 or width < 1 or rank_steps < 0 or temperature <= 0 or fp_price < 0
            or not np.isfinite([temperature, fp_price]).all()):
        raise ValueError("invalid Phase B hyperparameters")
    allowed = set(_ids(list(train_species), "train_species"))
    held = {str(v) for v in heldout_species}
    group = {str(k): str(v) for k, v in inner_group.items()}
    if allowed & held or set(group) != allowed or len(set(group.values())) < 2:
        raise ValueError("training, heldout or inner species split is invalid")
    parts, expected, names = [], None, None
    for queue in queues:
        part, mapping, names = _validated(queue, names)
        if set(mapping.values()) != allowed or (expected is not None and mapping != expected):
            raise ValueError("all training queues must share the allowed specimen panel")
        expected = mapping
        parts.append(part)
    if not parts:
        raise ValueError("no training queues")
    raw, base = [], []
    for block in sorted(set(group.values())):
        keep = [np.array([group[s] != block for s in p[1]]) for p in parts]
        partial = [tuple(a[m] for a in p) for m, p in zip(keep, parts)]
        core = _fit_core(partial, seed, epochs, width, rank_steps, temperature, fp_price)
        for mask, p in zip(keep, parts):
            z, prior, _ = _raw(p[0][~mask], core)
            raw.append(z)
            base.append(prior)
    full = _fit_core(parts, seed, epochs, width, rank_steps, temperature, fp_price)
    return VOIModel(names, full, FrozenScale.from_oof(np.concatenate(raw)),
                    FrozenScale.from_oof(np.concatenate(base)))

# V5 additions. Phase A frozen outputs only. The supervised target below
# is the marginal change of the training species' F1 at baseline, not its
# absolute difficulty. Calibration uses role-local out-of-fold predictions.

def voi_features(p, reliability, ir_mask, logits):
    """NumPy [N,625], [N,625], [N,1814], [N,5]. Pass post-mask logits."""
    p, r, mask, z = [np.asarray(x, float) for x in (p, reliability, ir_mask, logits)]
    n = len(p)
    for x, d in [(p, 625), (r, 625), (mask, 1814), (z, 5)]:
        if x.shape != (n, d):
            raise ValueError("V5 VOI feature dimensions")
    if not np.isfinite(z[:, 0]).all() or np.isnan(z).any() or np.isposinf(z).any():
        raise ValueError("invalid masked logits")
    if any(not ((x >= 0) & (x <= 1)).all() for x in (p, r, mask)):
        raise ValueError("out-of-range visible features")
    rr = softmax(z, axis=1)
    top = np.sort(rr, axis=1)[:, -2:]
    return dict(ir_coverage=mask.mean(1), gap_position=(1-mask[:, :454]).mean(1),
                missing_spread=(1-r).std(1), effective_support=r.mean(1),
                add_probability=p.max(1), add_uncertainty=(p*(1-p)).mean(1),
                weak_count=((p > .1) & (p < .35)).sum(1),
                route_confidence=(p*r).mean(1), top_margin=top[:, 1]-top[:, 0],
                top_entropy=-(rr*np.log(rr.clip(1e-12))).sum(1))


def _direction(a, b, species, fp_price):
    d = np.empty(len(a))
    def f(t):
        return np.divide(2*t[..., 0], t.sum(-1), out=np.ones_like(t[..., 0]),
                         where=t.sum(-1) > 0)
    for s in np.unique(species):
        j = species == s
        x = a[j].sum(0)
        d[j] = f(x+b[j]-a[j])-f(x)-fp_price*(b[j, 1]-a[j, 1])/j.sum()
    return d


@dataclass(frozen=True)
class DirectedVOI:
    models: tuple
    slopes: np.ndarray
    intercepts: np.ndarray

    def predict(self, features):
        raw = [m.predict(features) for m in self.models]
        scores = np.stack([t["score"] for t in raw])
        calibrated = scores*self.slopes[:, None]+self.intercepts[:, None]
        return dict(score=calibrated.mean(0), uncalibrated=scores.mean(0),
                    pred_dt=np.mean([t["pred_dt"] for t in raw], axis=0),
                    pred_dfp=np.mean([t["pred_dfp"] for t in raw], axis=0))

    def torch_module(self):
        """Equivalent frozen CPU/GPU inference. Input columns in models[0].keys order."""
        import torch
        from torch import nn
        class Frozen(nn.Module):
            def __init__(self, model):
                super().__init__()
                for num in range(7):
                    pars = [(c[0], c[1], *c[2], c[3])[num] for c in
                            [m.core for m in model.models]]
                    self.register_buffer("param"+str(num), torch.tensor(np.stack(pars)))
                den = np.array([m.score_scale.spread for m in model.models])
                cen = np.array([m.score_scale.center for m in model.models])
                scale = np.divide(model.slopes, den, out=np.zeros_like(den), where=den > 1e-8)
                self.register_buffer("scale", torch.tensor(scale))
                self.register_buffer("bias", torch.tensor(model.intercepts-scale*cen))

            def forward(self, x):
                c, s, W, b, V, v, w = [getattr(self, "param"+str(i)) for i in range(7)]
                X = (x.to(c)[None]-c[:, None])/s[:, None]
                o = torch.tanh(X@W+b[:, None])@V+v[:, None]
                p = o[..., :2].sigmoid()
                mu = nn.functional.softplus(o[..., 2:7])+1e-8
                feat = torch.cat((p, p*(1+mu[..., :2]), mu[..., 4:5]-mu[..., 3:4],
                                  mu[..., 2:3], o[..., 7:10].softmax(-1),
                                  o[..., 10:16].softmax(-1)), -1)
                return (((feat*w[:, None]).sum(-1))*self.scale[:, None]+self.bias[:, None]).mean(0)
        return Frozen(self).eval()


def fit_v5(queues, *, inner_group, train_species, heldout_species, seeds=(2026, 2027, 2028),
           epochs=60, width=12, rank_steps=12, temperature=.5, fp_price=.2,
           direction_fp=.02, ridge=.20):
    """Fit one role. Each training example must be an OOF Phase A pair.
    Prefer one queue per degradation. Frozen scales never fit to a test batch.
    """
    queues, train_species, heldout_species = list(queues), list(train_species), list(heldout_species)
    if len(queues) != 4 or not len(seeds) or direction_fp < 0 or not ridge > 0:
        raise ValueError("four paired training queues and positive shrinkage required")
    partition = {str(k): str(v) for k, v in inner_group.items()}
    models, slopes, intercepts = [], [], []
    for seed in seeds:
        model = fit_voi(queues, inner_group=partition, train_species=train_species,
                        heldout_species=heldout_species, seed=seed, epochs=epochs,
                        width=width, rank_steps=rank_steps, temperature=temperature,
                        fp_price=fp_price)
        parts = [_validated(q, model.keys)[0] for q in queues]
        xs, ys, weights = [], [], []
        for group in sorted(set(partition.values())):
            train = [np.array([partition[k] != group for k in row[1]]) for row in parts]
            core = _fit_core([tuple(x[m] for x in row) for m, row in zip(train, parts)],
                             seed, epochs, width, rank_steps, temperature, fp_price)
            for mask, row in zip(train, parts):
                x, sp, a, b, *_ = (v[~mask] for v in row)
                xs.append(model.score_scale.transform(_raw(x, core)[0]))
                ys.append(_direction(a, b, sp, direction_fp))
                _, ix, count = np.unique(sp, return_inverse=True, return_counts=True)
                weights.append(1/count[ix])
        x, y, w = [np.concatenate(v) for v in [xs, ys, weights]]
        w /= w.sum()
        dx, dy = x-w@x, y-w@y
        # Nonnegative slope. Weak OOF calibration shrinks toward the role mean.
        beta = max(0., (w@(dx*dy))/(w@(dx*dx)+ridge))
        slopes.append(beta)
        intercepts.append(w@y-beta*(w@x))
        models.append(model)
    return DirectedVOI(tuple(models), np.array(slopes), np.array(intercepts))
