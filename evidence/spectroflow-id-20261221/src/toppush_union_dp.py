"""SpectroFlow-ID+ | Phase A second-stage decision model.

Inputs to the *training* panel are re-detected, one-to-one matched outcomes of
cross-fitted physical menus. Never use these labels as inference features.
Shapes: N specimens, C=5 views [clean,mask10,mask25,snr20,snr10], A=6 slots
[K,T_safe,SUP_1,ADD_1,ADD_2,ADD_3]. Reference columns have fixed identity
within a specimen, not across specimens. Every row is one independent draw.

The count-convolution estimator is inherited from SpectroFlow-Omega. Its
gradient here is computed analytically by leave-one-row-out convolution.
The regret hinge and four-view union terms are complementary surrogates.
Torch uses the same float64 CPU algebra to return a first-order VJP. No
gradient is claimed through discrete menu construction or peak matching.
"""
from dataclasses import dataclass
import numpy as np

LIMITS = np.array([1.171, 0.960, 550./640])
SEEDS = (2026, 2027, 2028)


def _require(expr, msg):
    if not expr:
        raise ValueError(msg)


def _binary(x, name):
    x = np.asarray(x)
    _require(np.all((x == 0) | (x == 1)), name + " must be binary")
    return x.astype(bool)


def _counts(x, name):
    x = np.asarray(x)
    _require(np.isfinite(x).all() and (x >= 0).all() and (x == np.floor(x)).all(),
             name + " must contain nonnegative integers")
    return x.astype(np.int64)


def _mix(left, right):
    p, h = left
    q, k = right
    return np.convolve(p, q), np.convolve(h, q) + np.convolve(p, k)


def _f1(part, n):
    p, h = part
    if n == 0:
        return float(p[0])  # both spectra empty
    return float(np.sum(2*h / (n + np.arange(len(p)))))


def _cell(p, t, j, n):
    # p is [number of specimens in species, slots]. j is TP+FP.
    if len(p) == 1:
        cond = (2*t / (n+j)) if n else (j == 0).astype(float)
        return float((cond*p).sum()), cond
    laws = [(np.bincount(k, weights=w), np.bincount(k, weights=w*x))
            for k, w, x in zip(j, p, t)]
    unit = (np.ones(1), np.zeros(1))
    prefix = [unit]
    for law in laws:
        prefix.append(_mix(prefix[-1], law))
    cond = np.zeros_like(p)
    suffix = unit
    for i in range(len(p)-1, -1, -1):
        z, m = _mix(prefix[i], suffix)
        if n:
            cond[i] = np.sum(2*(m + z*t[i, :, None]) /
                             (n + j[i, :, None] + np.arange(len(z))), axis=-1)
        else:
            cond[i] = (j[i] == 0) * z[0]
        suffix = _mix(laws[i], suffix)
    return _f1(prefix[-1], n), cond


def exact_f1_dp(prob, tp, fp, n_ref):
    """One species x one view. Return E[F1] and conditional F1 per row/action.

    The conditional expectations are derivatives w.r.t. independent action
    masses before enforcing row sums. Apply a softmax VJP for a logit gradient.
    """
    p = np.asarray(prob, float)
    t, f, n = (_counts(x, k) for x, k in ((tp, 'tp'), (fp, 'fp'), (n_ref, 'n_ref')))
    _require(p.ndim == 2 and p.shape == f.shape == t.shape and min(p.shape)>0,
             "probability and count shapes")
    _require(n.shape == (len(p),) and (t <= n[:, None]).all(), "reference counts")
    _require((p >= 0).all() and np.allclose(p.sum(1), 1., rtol=0, atol=1.e-6),
             "invalid probabilities")
    return _cell(p, t, t+f, int(n.sum()))


def _scores(logits, valid):
    s, v = np.asarray(logits, float), _binary(valid, 'valid')
    _require(s.shape == v.shape and s.ndim >= 1 and s.shape[-1] >= 1
             and v[..., 0].all() and np.isfinite(s[v]).all(), "scores or K validity")
    return np.where(v, s, -np.inf), v


def choose_hard(logits, valid):
    """K must have score zero. Ties at the maximum (including edit ties) return K."""
    s, _ = _scores(logits, valid)
    _require((s[..., 0] == 0).all(), "K score must be zero")
    ties = (s == np.max(s, axis=-1, keepdims=True)).sum(-1) > 1
    return np.where(ties, 0, np.argmax(s, axis=-1))


def _hinge(left, right):
    # One deterministic subgradient. Rows with no candidate pair have no loss.
    n = left.shape[-1]
    i, j = left.argmax(-1), right.argmax(-1)
    a, b = left.max(-1), right.max(-1)
    ok = np.isfinite(a) & np.isfinite(b) & (a > b)
    gap = np.where(ok, a, 0.)-np.where(ok, b, 0.)
    eye = np.eye(n)
    return gap, ok[..., None]*(eye[i]-eye[j])


def toppush(logits, utility, valid):
    """Return row losses and d(loss)/d(logits). Supports wide variable-slot inputs.

    Include an eligible no-action baseline. The bound is for the score argmax,
    with all utility-optimal ties allowed. Re-score deployment tie fallback separately.
    """
    s, v = _scores(logits, valid)
    u = np.asarray(utility, float)
    _require(u.shape == s.shape and np.isfinite(u[v]).all(), "invalid training utility")
    u = np.where(v, u, 0.)
    best = np.where(v, u, -np.inf).max(-1, keepdims=True)
    return _hinge(s+(best-u), np.where(v & (u == best), s, -np.inf))


def trap_margin(logits, safe, valid, margin=0.1):
    """Highest trap vs highest safe edit. All-negative rows learn rejection via K."""
    s, v = _scores(logits, valid)
    good = _binary(safe, 'safe')
    _require(good.shape == s.shape and np.isfinite(margin) and margin >= 0, "trap inputs")
    good &= v
    good[..., 0] = False
    bad = v & ~good
    bad[..., 0] = False
    good[..., 0] = ~good.any(-1)
    return _hinge(np.where(bad, s+margin, -np.inf), np.where(good, s, -np.inf))


def _union(p, hits):
    # C_r = 1 - product of four miss probabilities. Division by (1-q) is unsafe.
    q = np.einsum('nca,ncar->ncr', p, hits)
    misses = 1.-np.clip(q, 0., 1.)
    d = np.stack([np.delete(misses, k, axis=1).prod(1) for k in range(4)], axis=1)
    return 1.-misses.prod(1), d


def union_coverage(prob, hits):
    """Four degradation views. Returns C[N,R] and dC/dq[N,4,R]."""
    p, h = np.asarray(prob, float), _binary(hits, 'hits')
    _require(p.ndim == 3 and p.shape[1] == 4 and h.ndim == 4 and
             p.shape == h.shape[:3] and (p >= 0).all() and
             np.allclose(p.sum(-1), 1., rtol=0, atol=1.e-6), "four-view panel required")
    return _union(p, h)


@dataclass(frozen=True)
class Weights:
    """Initial settings. If tuned, select on training-side inner species only."""
    clean: float = 0.35
    first: float = 0.25
    trap: float = 0.04
    union: float = 0.12
    protect: float = 0.20
    last_hit: float = 0.08
    retrieval: float = 0.06
    margin: float = 0.10
    lost: float = 0.03
    fp_cost: float = 0.01

    def __post_init__(self):
        _require(all(np.isfinite(v) and v >= 0 for v in vars(self).values())
                 and 0 < self.clean < 1, "bad weight")


def _dual(x):
    d = np.asarray(x, float)
    _require(d.shape == (3,) and np.isfinite(d).all() and np.all(d>=0), "three duals")
    return d


def dual_update(dual, rates, step=0.05):
    """One ascent step per complete TRAINING panel. rates[2] = total/(4*N)."""
    _require(np.isfinite(step) and step >= 0, "dual step")
    return np.maximum(_dual(dual)+step*(_dual(rates)-LIMITS), 0.)


class DecisionPanel:
    """Cross-fitted outcomes for training only. Exclude all evaluation labels.

    hits[N,5,6,R] is a reference-ID indicator after matching. fp[N,5,6]
    is the false peak count. Invalid slot labels must be zero. Use the very
    same specimen reference ordering in all views. ref_mask[N,R] marks real
    (not padded) reference columns. Optional retrieval[N,6] encodes the
    training-gallery readout as correct + 0.25*tanh(8*margin), or pure 0/1.
    Only its binary correctness contributes to decision utility and safety.
    Mark a specimen without an independent positive as all NaN. For a
    [N,5,6] input, degraded retrieval entries must all be NaN.
    """
    def __init__(self, species, valid, fp, hits, ref_mask, retrieval=None):
        sp = np.asarray(species)
        n = sp.size
        v, h, m = (_binary(x, k) for x,k in ((valid,'valid'), (hits,'hits'),
                                               (ref_mask,'ref_mask')))
        f = _counts(fp, 'fp')
        _require(n>0 and sp.shape == (n,) and v.shape == f.shape == (n,5,6)
                 and v[...,0].all(), "one full six-slot panel per specimen")
        _require(m.ndim==2 and m.shape[0]==n and h.shape == v.shape+(m.shape[1],),
                 "inconsistent identity axis")
        _require(not h[~v].any() and not f[~v].any() and
                 not (h & ~m[:,None,None,:]).any(), "labels on padding or illegal slots")
        self.n, self.valid, self.hits, self.fp = n, v, h, f
        self.species, self.ref_mask = sp.copy(), m
        self.tp, self.nr = h.sum(-1), m.sum(-1)
        self.count = self.tp+f
        self.lost = (h[:,:,0:1] & ~h).sum(-1)
        self.erase = (self.tp[:,:,0:1]>0) & (self.tp == 0)
        self.k_union = h[:,1:,0].any(1).astype(float)
        self.safe = (v & (self.lost==0) & (f<=f[:,:,:1]) &
                     ((self.tp>self.tp[:,:,:1]) | (f<f[:,:,:1])))
        _, ids = np.unique(sp, return_inverse=True)
        self.groups = [np.flatnonzero(ids == g) for g in np.unique(ids)]
        self.spec_w = np.zeros(n)
        self.ref_w = np.zeros(n)
        self.ret_w = np.zeros(n)
        self.ret = np.zeros((n, 6))
        eligible = np.zeros(n, bool)
        if retrieval is not None:
            r = np.asarray(retrieval, float)
            if r.shape == v.shape:
                _require(np.isnan(r[:,1:]).all(), "gallery supervision is clean-only")
                r = r[:,0]
            _require(r.shape == (n,6), "retrieval shape")
            eligible = np.isfinite(r[:,0])
            _require(np.all(np.isfinite(r[v[:,0] & eligible[:,None]]))
                     and np.isnan(r[~eligible]).all(), "incomplete retrieval labels")
            self.ret = np.where(eligible[:,None] & v[:,0], r, 0.)
        # A margin decrease with unchanged correctness must not veto a saved
        # FP. A margin increase between two wrong answers is not a rescue.
        # Keep the original encoding for audit; continuous margins are learned
        # by the upstream proposal model separately.
        self.retrieved = (self.ret > .5).astype(float)
        rgain = self.retrieved - self.retrieved[:,:1]
        self.safe[:,0] |= (v[:,0] & (self.lost[:,0]==0) &
                           (f[:,0]<=f[:,0,:1]) & (rgain>0))
        self.safe[:,0] &= (rgain >= 0)
        self.f1_delta = np.zeros_like(f, dtype=float)
        for g in self.groups:
            self.spec_w[g] = 1./len(g)
            refs = self.nr[g].sum()
            if refs:
                self.ref_w[g] = 1./refs
            pos = g[eligible[g]]
            if len(pos):
                self.ret_w[pos] = 1./len(pos)
            # Offline marginal of switching one row, holding others fixed at K.
            t0, j0 = self.tp[g,:,0], self.count[g,:,0]
            t = self.tp[g]+(t0.sum(0)-t0)[...,None]
            den = refs+self.count[g]+(j0.sum(0)-j0)[...,None]
            val = np.divide(2.*t, den, out=np.ones_like(t,float), where=den>0)
            self.f1_delta[g] = val-val[:,:,:1]
        self.spec_w /= len(self.groups)
        self.ref_w /= max(1, sum(self.nr[g].sum()>0 for g in self.groups))
        self.ret_w /= max(1., self.ret_w.sum())
        self.bw = np.zeros((3,n,5,1))
        self.bw[0,:,0,0] = self.spec_w
        self.bw[1,:,1:,0] = self.spec_w[:,None]/4.
        self.bw[2,:,1:,0] = 1./(4*n)
        self.floor = self.rates(np.where(v, f, np.inf).min(-1))

    def restrict(self, allowed):
        """Rebuild on a subset of slots chosen by a visible, cross-fitted gate.

        allowed is a binary [N,5,6] mask. An existing invalid slot stays
        invalid. A gate may never close K. Recompute all floors and losses so
        a vetoed edit cannot give a fictitious feasible budget or target.
        """
        keep = _binary(allowed, 'allowed')
        _require(keep.shape == self.valid.shape and keep[...,0].all(),
                 'gate must preserve the full panel and K')
        keep &= self.valid
        ret = np.where((self.ret_w[:,None]>0) & keep[:,0], self.ret, np.nan)
        return DecisionPanel(self.species, keep, self.fp*keep,
                             self.hits & keep[...,None], self.ref_mask, ret)

    def rates(self, fp_by_row):
        return np.einsum('kij,ij->k', self.bw[...,0], fp_by_row)

    def _macro(self, p):
        scores = np.zeros(5)
        d = np.zeros(p.shape)
        for g in self.groups:
            refs = self.nr[g].sum()
            for c in range(5):
                f, cond = _cell(p[g,c], self.tp[g,c], self.count[g,c], refs)
                scores[c] += f
                d[g,c] = cond
        return scores/len(self.groups), d/len(self.groups)

    def hard_metrics(self, logits):
        a = choose_hard(logits, self.valid)
        q = np.eye(6)[a]
        fp = (self.fp*q).sum(-1)
        tp = (self.tp*q).sum(-1)
        scores = np.zeros(5)
        for g in self.groups:
            t = tp[g].sum(0)
            den = self.nr[g].sum()+t+fp[g].sum(0)
            scores += np.divide(2*t, den, out=np.ones(5), where=den>0)
        u, _ = _union(q[:,1:], self.hits[:,1:])
        final = (q[:,0]*self.retrieved).sum(-1)
        initial = self.retrieved[:,0]
        present = self.ret_w>0
        return dict(f1_by_view=scores/len(self.groups), rates=self.rates(fp),
                    raw_degraded_fp=int(fp[:,1:].sum()), raw_degraded_tp=int(tp[:,1:].sum()),
                    top1=float(self.ret_w@final) if present.any() else None,
                    retrieval_queries=int(present.sum()),
                    retrieval_fixed=int(np.sum(present & (final>initial))),
                    retrieval_broken=int(np.sum(present & (final<initial))),
                    distinct_degraded=int(u.sum()))

    def loss_grad(self, logits, dual=(0.,0.,0.), weights=Weights(), temperature=1.):
        """Full-panel loss and exact first derivative w.r.t. six-slot logits.

        K is fixed to 0 at the model output. Diagnostic hard metrics must be
        compared to soft rates. No post-hoc quota is applied to a test batch.
        """
        s, v = _scores(logits, self.valid)
        _require((s[...,0] == 0.).all() and np.isfinite(temperature)
                 and temperature>0, "fixed K and positive temperature required")
        w, dual = weights, _dual(dual)
        p = np.exp((s-s.max(axis=-1,keepdims=True))/temperature)
        p /= p.sum(-1,keepdims=True)
        cw = np.array([w.clean]+[(1.-w.clean)/4]*4)
        roww = self.spec_w[:,None]*cw
        f1, dp = self._macro(p)
        dp *= -cw[None,:,None]
        loss = -float(f1@cw)
        rates = self.rates((p*self.fp).sum(-1))
        price = np.einsum('k,kijl->ijl', dual, self.bw)
        loss += float(dual@(rates-LIMITS))
        dp += self.fp*price
        u = (self.f1_delta - w.lost*self.lost - w.last_hit*self.erase -
             (w.fp_cost+price/roww[...,None])*(self.fp-self.fp[:,:,:1]))
        u[:,0] += w.retrieval*(self.retrieved-self.retrieved[:,:1])
        first, ds1 = toppush(s, u, v)
        trap, ds2 = trap_margin(s, self.safe, v, w.margin)
        loss += float(np.sum(roww*(w.first*first+w.trap*trap)))
        ds = roww[...,None]*(w.first*ds1+w.trap*ds2)
        coverage, others = _union(p[:,1:], self.hits[:,1:])
        union = float(np.sum(self.ref_w*coverage.sum(1)))
        protected = np.maximum(self.k_union-coverage,0.)
        protection = float(np.sum(self.ref_w*protected.sum(1)))
        loss += -w.union*union+w.protect*protection
        dc = self.ref_w[:,None]*(-w.union-w.protect*(self.k_union>coverage))
        dp[:,1:] += np.einsum('nr,ncr,ncar->nca',dc,others,self.hits[:,1:])
        last = roww[...,None]*self.erase
        loss += w.last_hit*float(np.sum(last*p))
        dp += w.last_hit*last
        dr = self.ret_w[:,None]*self.retrieved
        loss -= w.retrieval*float(np.sum(p[:,0]*dr))
        dp[:,0] -= w.retrieval*dr
        ds += p*(dp-np.sum(dp*p,axis=-1,keepdims=True))/temperature
        info = dict(rates=rates, floor=self.floor.copy(), f1_by_view=f1,
                    expected_top1=float(np.sum(p[:,0]*dr)) if self.ret_w.any() else None,
                    union=union, protection=protection, first=float((roww*first).sum()),
                    trap=float((roww*trap).sum()), hard=self.hard_metrics(s))
        return float(loss), ds, info

    def torch_loss(self, logits, dual=(0.,0.,0.), weights=Weights(), temperature=1.):
        """Torch training interface returning (scalar_loss_tensor, diagnostics).

        The score VJP is evaluated on the CPU, with a single tensor transfer
        each way. This first-order bridge does not support second derivatives.
        """
        import torch
        s = logits.detach().cpu().double().numpy()
        value, grad, diag = self.loss_grad(s, dual, weights, temperature)
        d = torch.as_tensor(grad,device=logits.device,dtype=logits.dtype)
        # Masking before differencing avoids (-inf)-(-inf) at padded locations.
        x = torch.where(torch.as_tensor(self.valid,device=logits.device), logits, 0.)
        return x.new_tensor(value) + ((x-x.detach())*d).sum(), diag


def _design(features, valid, mean=None, scale=None):
    v = _binary(valid,'valid')
    x = np.asarray(features,float)
    _require(x.ndim >= 2 and x.shape[:-1] == v.shape and v.shape[-1]==6 and
             x.shape[-1]>0 and v[...,0].all() and np.isfinite(x[v]).all(),
             "finite legal features with shape [...,6,D] required")
    if mean is None:
        xm = x[...,1:,:][v[...,1:]]
        # A K-only training menu is legal but carries no learnable actions.
        mean = xm.mean(0) if len(xm) else np.zeros(x.shape[-1])
        scale = xm.std(0) if len(xm) else np.ones(x.shape[-1])
        scale[scale < 1.e-7] = 1.
    _require(mean.shape == scale.shape == (x.shape[-1],), "feature schema changed")
    x = (np.where(v[...,None], x, mean)-mean)/scale
    # T, SUP and the shared ADD head. No condition, order or specimen IDs.
    typ = np.eye(4)[[0,1,2,3,3,3],1:]
    x = np.concatenate((x,np.broadcast_to(typ,v.shape+(3,))),axis=-1)
    return x, mean, scale


@dataclass
class Arbiter:
    """Portable trained state. History is training-only and not saved with weights."""
    seed: int
    mean: np.ndarray
    scale: np.ndarray
    params: tuple
    history: list
    trained_kinds: tuple = (True, True, True)  # T, SUP, shared ADD

    def score(self, features, valid):
        x,_,_ = _design(features, valid, self.mean, self.scale)
        if len(self.params) == 4:
            x = np.tanh(x@self.params[0]+self.params[1])
        z = x@self.params[-2]+self.params[-1]
        z[...,0] = 0.
        # A risk gate can suppress all examples of one kind during training.
        # Never let its untrained coefficients publish an edit in deployment.
        # Remain finite for a valid offered slot, including entropy diagnostics.
        seen = _binary(self.trained_kinds, 'trained_kinds')
        _require(seen.shape==(3,), "expected T, SUP, ADD indicators")
        z[...,1:] = np.where(seen[[0,1,2,2,2]], z[...,1:], -30.)
        return np.where(valid,z,-np.inf)

    def save(self, path):
        with open(path,'wb') as stream:
            np.savez_compressed(stream,seed=self.seed,mean=self.mean,scale=self.scale,
                                trained_kinds=self.trained_kinds,
                                **{'p%d'%j:p for j,p in enumerate(self.params)})

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            pars = tuple(f['p%d'%j] for j in range(4 if 'p2' in f else 2))
            seen = _binary(f['trained_kinds'],'trained_kinds') if 'trained_kinds' in f else np.ones(3,bool)
            _require(seen.shape==(3,), "invalid checkpoint action indicators")
            return cls(int(f['seed']),f['mean'],f['scale'],pars,[],tuple(seen.tolist()))


def fit_arbiter(features, panel, *, seed=2026, linear=False, hidden=16,
                epochs=50, lr=.01, temperature=1., dual_step=.05,
                weights=Weights(), backend='torch', device='cpu'):
    """Train H on TRAINING OOF menus only. Call afresh per role and seed.

    features[N,5,6,D] must contain only legal input, first-stage predictions
    and rendered geometry. 'linear=True' is the same-menu Simple control.
    Same initialization, full-panel loss and Adam constants for both backends.
    Hyperparameters and epoch count are selected only within the training role.
    """
    _require(epochs>=1 and lr>0 and hidden>=1 and backend in ('numpy','torch'),"optimizer")
    x, mean, scale = _design(features,panel.valid)
    seen = tuple(bool(panel.valid[...,j].any()) for j in (1,2,slice(3,None)))
    d = x.shape[-1]
    rng = np.random.default_rng(seed)
    pars = [] if linear else [rng.normal(0,1./np.sqrt(d),(d,hidden)), np.zeros(hidden)]
    pars += [rng.normal(0,.04,d if linear else hidden), np.zeros(1)]
    if not panel.valid[...,1:].any():
        # No supervision for edits. Do not deploy a random initialization.
        model = Arbiter(seed, mean, scale, tuple(np.zeros_like(x) for x in pars), [], seen)
        model.history.append(dict(epoch=0, abstain_only=True, floor=panel.floor.copy()))
        return model
    if backend == 'torch':
        import torch
        tx = torch.as_tensor(x, dtype=torch.float64, device=device)
        theta = [torch.nn.Parameter(torch.tensor(q, dtype=tx.dtype, device=device))
                 for q in pars]
        opt = torch.optim.Adam(theta, lr=lr)
    else:
        m = [np.zeros_like(q) for q in pars]
        r = [np.zeros_like(q) for q in pars]
    history, dual = [], np.zeros(3)
    for epoch in range(1, epochs+1):
        if backend == 'torch':
            opt.zero_grad(set_to_none=True)
            a = tx if linear else torch.tanh(tx@theta[0]+theta[1])
            edit = a[...,1:,:]@theta[-2]+theta[-1]
            z = torch.cat([torch.zeros_like(edit[...,:1]),edit],dim=-1)
            loss,info = panel.torch_loss(z,dual,weights,temperature)
            loss.backward()
            opt.step()
            value = float(loss.detach().cpu())
        else:
            a = x if linear else np.tanh(x@pars[0]+pars[1])
            z = a@pars[-2]+pars[-1]
            z[...,0] = 0.
            value,dz,info = panel.loss_grad(z,dual,weights,temperature)
            dz[...,0] = 0.
            grads = [(a*dz[...,None]).sum((0,1,2)),np.array([dz.sum()])]
            if not linear:
                da = dz[...,None]*pars[-2]*(1-a*a)
                grads = [x.reshape(-1,d).T@da.reshape(-1,hidden),da.sum((0,1,2))]+grads
            for q,g,a1,a2 in zip(pars,grads,m,r):
                a1[:] = .9*a1+.1*g
                a2[:] = .999*a2+.001*g*g
                q -= lr*(a1/(1-.9**epoch))/(np.sqrt(a2/(1-.999**epoch))+1.e-8)
        history.append(dict(epoch=epoch,loss=value,dual=dual.copy(),**info))
        dual = dual_update(dual, info['rates'], dual_step)
    if backend == 'torch':
        pars = [q.detach().cpu().numpy().copy() for q in theta]
    model = Arbiter(seed,mean,scale,tuple(pars),history,seen)
    _,_,info = panel.loss_grad(model.score(features,panel.valid), dual, weights, temperature)
    history.append(dict(epoch=epochs+1,dual=dual.copy(),post_fit=True,**info))
    return model


def predict_ensemble(models, features, valid):
    """Three-seed raw-logit average on a COMMON rendered menu, then hard selection.

    Return (mean_logits, slot_indices). Use Arbiter.score for single-seed reports.
    """
    models = list(models)
    _require(sorted(m.seed for m in models)==list(SEEDS), "expected 2026/2027/2028")
    scores = np.stack([m.score(features,valid) for m in models]).mean(0)
    return scores, choose_hard(scores, valid)
