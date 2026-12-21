"""Signal-only eligibility for R2 and independent counterfactual edit risk.
I/O is NumPy. A gate admits an expert; it cannot select the published spectrum.
"""
from dataclasses import dataclass,asdict
from math import sqrt
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

NOISE_CONV=0.6744897501960817*sqrt(6.)

def quality(ir,observed):
    """(H,C) on observed, normalized IR. Differencing stops at every gap."""
    x=np.asarray(ir,float); m=np.asarray(observed)
    if x.shape!=(1814,) or m.shape!=x.shape or m.dtype.kind!='b':
        raise ValueError('expected IR and boolean mask on 1814 samples')
    if not np.isfinite(x[m]).all():
        raise ValueError('nonfinite observed point')
    ok=m[:-2]&m[1:-1]&m[2:]
    if not ok.any():return 0.,float(m.mean())
    y=np.where(m,x,0.)
    return float(np.median(np.abs(np.diff(y,2)[ok]))),float(m.mean())

@dataclass(frozen=True)
class Route:
    sigma_cut:float
    power:float=1.
    def __post_init__(self):
        if not np.isfinite([self.sigma_cut,self.power]).all() or self.sigma_cut<=0 or self.power<0:
            raise ValueError('invalid route')
    def decide(self,H,C):
        if not np.isfinite([H,C]).all() or H<0 or not 0<=C<=1:
            raise ValueError('invalid H or C')
        proxy=H*(C**self.power)/NOISE_CONV if C>0 else 0.
        return bool(proxy>=self.sigma_cut)
    def __call__(self,ir,observed):
        return self.decide(*quality(ir,observed))
    def as_dict(self):return asdict(self)

def train_cutoff(hc,relative_strength,species,allowed_species,power=1.):
    """Fit on *training* calibration examples with two ordered noise strengths.
    No test statistics, SNR IDs, peak labels or empirical test thresholds.
    relative_strength 0/1 refers solely to the augmentation arms in training.
    """
    a=np.asarray(hc,float);t=np.asarray(relative_strength);s=np.asarray(species)
    if a.shape!=(len(s),2) or s.ndim!=1 or t.shape!=s.shape or not set(s)<=set(allowed_species):
        raise ValueError('fit scope')
    if not np.isfinite(a).all() or (a<0).any() or (a[:,1]>1).any() or set(t)!={0,1}:
        raise ValueError('invalid calibration')
    u=a[:,0]*a[:,1]**power/NOISE_CONV
    pairs=[]
    for sp in np.unique(s):
        v=[u[(s==sp)&(t==k)] for k in (0,1)]
        if all(len(j) for j in v):pairs.append([np.median(j) for j in v])
    if not pairs:raise ValueError('no paired training species')
    low,high=np.median(pairs,axis=0)
    if not high>low>0:raise ValueError('noise order not identified')
    return Route(float(np.sqrt(low*high)),power)

def marginal_f1(T,N,P,dt,dn):
    """Training-only consequence. N = references; P = detections; T = matches."""
    if min(N,P,T,P+dn,T+dt)<0 or T>min(N,P) or T+dt>min(N,P+dn):
        raise ValueError('invalid matching transition')
    return (2*(T+dt)/(N+P+dn) if N+P+dn else 1.)-(2*T/(N+P) if N+P else 1.)

# The following small models are cross-fitted on TRAINING action outcomes.
# Shared observables never include specimen, actual class, target support or true hits.
BASE_FIELDS = ('H', 'C', 's_peaks', 'y_peaks', 'shape_l1', 'removed', 'inserted',
               'dropped_conf', 'dropped_height', 'agreement', 'match_risk', 'uncertainty')
SUP_FIELDS = ('sup_saved', 'sup_loss', 'sup_last', 'sup_flip', 'sup_any_safe', 'sup_flip_known')
MARGINAL_FIELDS = ('marginal_safe_gain', 'marginal_rescue', 'marginal_harm', 'marginal_contrast')
RISK_FIELDS = BASE_FIELDS + SUP_FIELDS + MARGINAL_FIELDS
EVENTS = ('saved_fp_no_loss', 'loses_reference', 'loses_last', 'empty_to_false',
          'empty_to_true', 'false_to_true', 'gains_reference', 'new_false_only',
          'retrieval_flip')


def consequences(base_hits, new_hits, base_fp, new_fp, retrieval_harmed=np.nan):
    """No known loss in event 0. Event 8 is undefined without gallery supervision."""
    a, b = set(base_hits), set(new_hits)
    harm = float(retrieval_harmed)
    if min(base_fp, new_fp) < 0 or (not np.isnan(harm) and harm not in (0., 1.)):
        raise ValueError('bad counts or retrieval outcome')
    e = not a and not base_fp
    return np.array([new_fp < base_fp and not a-b and harm != 1.,
                     bool(a-b), bool(a and not b), e and not b and new_fp > 0,
                     e and bool(b), not a and base_fp > 0 and bool(b), bool(b-a),
                     not b and new_fp > 0 and not (not a and base_fp > 0), harm],
                    dtype=float)


def _observed(x):
    if set(x) != set(RISK_FIELDS):
        raise ValueError('unregistered risk feature')
    a = np.stack([np.asarray(x[k], float) for k in RISK_FIELDS], axis=-1)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError('bad risk data')
    return a


@dataclass(frozen=True)
class Risk:
    # Geometry uses every labeled training view. The retrieval block has its
    # own scaler so even normalization is invariant to missing-label rows.
    mean: np.ndarray
    std: np.ndarray
    beta: np.ndarray
    flip_samples: np.ndarray   # observed rows, positive rows, eligible species

    def __post_init__(self):
        d = len(RISK_FIELDS)
        if (self.mean.shape != (2, d) or self.std.shape != (2, d)
                or self.beta.shape != (d+1, len(EVENTS))
                or self.flip_samples.shape != (3,)
                or not all(np.isfinite(v).all() for v in vars(self).values())
                or (self.std <= 0).any() or (self.flip_samples < 0).any()
                or (self.flip_samples[1:] > self.flip_samples[0]).any()):
            raise ValueError('invalid risk checkpoint')

    @property
    def has_flip(self):
        return bool(self.flip_samples[2] >= 2)

    def predict(self, x):
        a = _observed(x)
        p = np.empty((len(a), len(EVENTS)))
        for i, endpoint in enumerate((slice(None, -1), slice(-1, None))):
            z = np.clip((a - self.mean[i])/self.std[i], -5., 5.)
            p[:, endpoint] = expit(np.c_[np.ones(len(z)), z] @ self.beta[:, endpoint])
        return p

    def save(self, path):
        with open(path, 'wb') as file:
            np.savez(file, fields=RISK_FIELDS, events=EVENTS, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if (not {'fields', 'events'} <= set(f.files)
                    or tuple(f['fields']) != RISK_FIELDS or tuple(f['events']) != EVENTS):
                raise ValueError('risk schema mismatch, refit this role')
            return cls(f['mean'], f['std'], f['beta'], f['flip_samples'])


def _block(a, y, species, reg):
    """All outcomes in one block share the same observation mask."""
    d = a.shape[1]
    _, i, n = np.unique(species, return_inverse=True, return_counts=True)
    b = np.zeros((d+1, y.shape[1]))
    if not len(n):
        return np.zeros(d), np.ones(d), b
    w = (1/(n[i]*len(n)))[:, None]
    mu = (w.T @ a)[0]
    sd = np.sqrt((w.T @ (a-mu)**2)[0])
    sd[sd < 1.e-6] = 1.
    z = np.c_[np.ones(len(a)), np.clip((a-mu)/sd, -5., 5.)]
    # A sole species or constant endpoint supplies only a smoothed prior.
    variable = (np.ptp(y, axis=0) > 0) & (len(n) >= 2)
    prior = (len(n) * (w.T @ y)[0] + .5) / (len(n) + 1.)
    b[0] = np.log(prior/(1.-prior))
    if variable.any():
        t = y[:, variable]
        shape = (d+1, t.shape[1])
        lam = reg*np.r_[.02, np.ones(d)][:, None]

        def fun(v):
            q = v.reshape(shape)
            f = z @ q
            loss = (w*(np.logaddexp(0., f)-t*f)).sum() + .5*(lam*q**2).sum()
            return loss, (z.T @ (w*(expit(f)-t)) + lam*q).ravel()

        sol = minimize(fun, b[:, variable].ravel(), jac=True, method='L-BFGS-B')
        if not sol.success:
            raise ArithmeticError(sol.message)
        b[:, variable] = sol.x.reshape(shape)
    return mu, sd, b


def fit_risk(x, y, species, allowed_species, reg=.05):
    """Train on all nominated OOF actions, before the release decision.

    The first eight outcomes are always defined. A missing retrieval label is
    excluded from both scale estimation and the species-balanced proper loss
    for event nine. With no usable galleries predict .5 and set has_flip=False.
    """
    a, s, y = _observed(x), np.asarray(species), np.asarray(y, float)
    if s.shape != (len(a),) or not len(a) or not set(s) <= set(allowed_species):
        raise ValueError('fit scope')
    if (y.shape != (len(a), len(EVENTS)) or not np.isin(y[:, :-1], [0, 1]).all()
            or not np.isin(y[:, -1][~np.isnan(y[:, -1])], [0, 1]).all()
            or not np.isfinite(reg) or reg <= 0):
        raise ValueError('risk labels')
    observed = np.isfinite(y[:, -1])
    mu, sd, beta = _block(a, y[:, :-1], s, reg)
    mr, sr, br = _block(a[observed], y[observed, -1:], s[observed], reg)
    counts = np.asarray([observed.sum(), y[observed, -1].sum(), len(set(s[observed]))], int)
    return Risk(np.stack((mu, mr)), np.stack((sd, sr)), np.c_[beta, br], counts)
