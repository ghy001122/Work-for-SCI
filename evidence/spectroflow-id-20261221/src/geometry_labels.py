"""Outcome-side operations for cross-fitted training labels only.

Do not import these routines into the proposal or inference path. The caller
must limit *all* inputs to the current training role. Role checks below are
local safeguards, not a substitute for species-separated splitting. Never pass
an evaluation gallery. The geometry matches abdaf14/frozen_geometry.py.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
if __package__:
    from . import sup_menu as sm
    from . import dfine_shift as df
    from .lightglue_spec import profile_cost
else:
    import sup_menu as sm
    import dfine_shift as df
    from lightglue_spec import profile_cost

AX = sm.AXIS
UNKNOWN = df.make_target([], supported=False)


def _mask(x, shape):
    a = np.asarray(x)
    if a.shape != shape or not np.isin(a, (0, 1)).all():
        raise ValueError("invalid visibility mask")
    return a.astype(bool)


def _token(x):
    if (not isinstance(x, (str, int, np.integer))
            or isinstance(x, (bool, np.bool_)) or not str(x).strip()):
        raise ValueError("expected nonempty specimen / species identifiers")
    return str(x)


@dataclass(frozen=True, eq=False)
class _Gallery:
    support: np.ndarray
    vectors: np.ndarray
    positive: int

    def values(self, spectra):
        x = np.asarray(spectra, float)[:, self.support]
        norm = np.linalg.norm(x, axis=1)
        sim = x @ self.vectors.T
        best = sim.argmax(1)  # stable species order as in the frozen readout
        pos = sim[:, self.positive].copy()
        sim[:, self.positive] = -np.inf
        margin = np.divide(pos - sim.max(1), norm, out=np.full(len(x), np.nan), where=norm > 0)
        # A zero-norm query cannot be retrieved, but has no directional margin.
        correct = (norm > 0) & (best == self.positive)
        return margin, correct.astype(float)+.25*np.tanh(8* np.nan_to_num(margin))


def training_gallery(spectra, masks, ids, species, *, query_id, query_species,
                     role_ids, donor_ids=(), clean=True, donor_species=()):
    """Training pseudo-gallery, one different exemplar per species. Otherwise None.

    Pass role_ids from the legal training-label manifest, excluding all outer,
    external and unrelated roles. Pass actual donor_ids and donor_species from
    the *upstream* fit to catch gallery/donor overlap. Empty donor inputs mean
    the fitting role has no such rows. A degraded view should use gallery=None.
    """
    if not isinstance(clean, (bool, np.bool_)) or not clean:
        raise ValueError("no gallery supervision on degraded views")
    q, sp = _token(query_id), _token(query_species)
    labels = [_token(x) for x in species]
    names = [_token(x) for x in ids]
    if len(set(names)) != len(names) or len(set(labels)) != len(names) or len(labels)!=len(names):
        raise ValueError("one distinct gallery specimen per distinct species")
    keys = set(names) | {q}
    allowed = {_token(x) for x in role_ids}
    if q in names or not keys <= allowed or keys.intersection(map(_token, donor_ids)):
        raise ValueError("self-retrieval, excluded split or donor leakage")
    if (set(labels) | {sp}).intersection(map(_token, donor_species)):
        raise ValueError("gallery species seen by upstream donor model")
    g = np.asarray(spectra, dtype=float)
    if g.shape != (len(names), 625):
        raise ValueError("expected one 625-point vector per gallery ID")
    m = _mask(masks, g.shape)
    if not np.isfinite(g[m]).all():
        raise ValueError("nonfinite gallery on observed support")
    common = m.all(0)
    if sp not in labels or len(labels) < 2 or not common.any():
        return None
    order = sorted(range(len(labels)), key=labels.__getitem__)
    v = g[order][:, common]
    norm = np.linalg.norm(v, axis=1)
    if np.any(norm == 0):
        raise ValueError("a gallery item has zero norm on the common support")
    return _Gallery(common, v/norm[:,None], order.index(labels.index(sp)))


@dataclass(frozen=True, eq=False)
class ReserveContext:
    """Only in label batches, never in forward()/checkpoints or visible features.

    The eligible third-position competition depends on the *current* detached
    within-family ranks and shifts. Recompute it before using the training
    gallery. No T score exists in the proposal network. Rare exact T aliases
    are masked later by the actual six-slot simulator, as are changes caused
    by averaging three seeds. Report realized competition again on OOF menus.
    """
    gallery: _Gallery
    parent: np.ndarray
    cap: float
    # (pool row, family, center, width, height) in canonical template order
    rows: tuple
    n: int

    def labels(self, rank, shift_probs, shift_options=None):
        """Returns NaN outside the legal, re-rendered third-slot choice set."""
        scores = np.asarray(rank, float)
        probs = np.asarray(shift_probs, float)
        if scores.shape != (self.n,) or probs.shape != (self.n,18):
            raise ValueError('unaligned reserve proposals')
        target = np.full(self.n, np.nan)
        if len(self.rows) < 3:
            return target
        lines = [sm.Line(f,mu,w,h,float(scores[j]),probs[j])
                 for j,f,mu,w,h in self.rows]
        by_line = {id(line):spec[0] for line,spec in zip(lines,self.rows)}
        available = sm.add_pool(self.parent,lines,cap=self.cap,shift_options=shift_options)
        # Same ranked physical representatives, greedy exclusion and final
        # continuous centers as in sup_menu. No true-match filtering here.
        for _ in range(2):
            if not available:
                return target
            first=available[0]
            available=[a for a in available[1:]
                       if abs(a.center-first.center)>16. and
                       not np.array_equal(a.shifted.spectrum,first.shifted.spectrum)]
        if not available:
            return target
        x = np.stack([self.parent]+[a.shifted.spectrum for a in available])
        margin, value = self.gallery.values(x)
        if not np.isfinite(margin[0]):
            return target
        # Exact tie convention of the role's pseudo-gallery, including
        # zero margins. Flips dominate the bounded within-class change.
        correct = (value > .5).astype(float)
        delta = correct[1:] - correct[0] + .25*np.tanh(8.*(margin[1:]-margin[0]))
        for proposal,v in zip(available,delta):
            target[by_line[id(proposal.line)]]=v
        return target


@dataclass(frozen=True, eq=False)
class Score:
    hits: dict                    # int reference cm^-1 -> matched prediction cm^-1
    extra: tuple                  # unmatched predictions
    pred: tuple                   # all score-domain predictions
    n_ref: int
    rmse: float

    @property
    def tp(self): return len(self.hits)

    @property
    def fp(self): return len(self.extra)

    @property
    def state(self): return 2 if self.hits else int(bool(self.pred))

    @property
    def f1(self):
        den = self.n_ref+len(self.pred)
        return 2.*self.tp/den if den else 1.


class Labeler:
    """One reference specimen. Make a separate instance for degraded views."""
    def __init__(self, y, ym, *, gallery=None):
        r = np.asarray(y, dtype=float)
        mask = _mask(ym, (625,))
        if r.shape != (625,) or not mask.any() or not np.isfinite(r[mask]).all():
            raise ValueError("unscorable reference")
        if gallery is not None and not isinstance(gallery, _Gallery):
            raise TypeError("use training_gallery()")
        self.gallery = gallery
        self.y, self.mask = np.where(mask, r, 0.), mask
        spans = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1,2)
        self.sections = [(l,h,l+sm._peaks(self.y[l:h])[0]) for l,h in spans]
        self.reference_cm = AX[np.concatenate([rr for _,_,rr in self.sections])].astype(int)
        self.reference_cm.setflags(write=False)

    def score(self, x):
        """Detect on each continuous run; maximize cardinality, then minimize distance."""
        a = np.asarray(x, dtype=float)
        if a.shape != (625,) or not np.isfinite(a).all():
            raise ValueError("expected finite prediction")
        hits, extra, pred = {}, [], []
        for lo, hi, rr in self.sections:
            pp = lo + sm._peaks(a[lo:hi])[0]
            pred.extend(map(int, AX[pp]))
            used = np.zeros(len(pp), bool)
            if len(pp) and len(rr):
                delta = np.abs(rr[:,None]-pp[None,:])
                row,col = linear_sum_assignment(np.where(delta<=4, delta/4., min(delta.shape)+1.))
                ok = delta[row,col] <= 4
                used[col[ok]] = True
                for i,j in zip(rr[row[ok]],pp[col[ok]]):
                    hits[int(AX[i])] = int(AX[j])
            extra.extend(map(int, AX[pp[~used]]))
        error = float(np.sqrt(np.mean((a[self.mask]-self.y[self.mask])**2)))
        return Score(hits,tuple(extra),tuple(pred),len(self.reference_cm),error)

    def _covered(self, center, radius):
        # Use one guard sample beyond both ends, so a peak exactly at the
        # tolerance edge is not censored by the segment boundary.
        lo = np.searchsorted(AX, center-radius, side='left')-1
        hi = np.searchsorted(AX, center+radius, side='right')
        return lo >= 0 and hi < len(AX) and self.mask[lo:hi+1].all()

    def family_targets(self, S, pool, cap, *, lost_cost=1.5, fp_cost=.35):
        """Training-only full-pool labels. No target-dependent candidate pruning.

        Utility is gain - lost_cost*loss - fp_cost*delta_FP on the *unshifted*
        rerendered template. Matchability and offset support are separate.
        Partial masks produce NaNs/unknowns. Alternative renderings recovering
        one real identity share unit weight. Non-template comparisons are made
        by scoring the actual output in menu_targets, not reusing these labels.
        """
        if not np.isfinite([lost_cost,fp_cost,cap]).all() or min(lost_cost,fp_cost)<0 or cap<=0:
            raise ValueError("invalid costs or training cap")
        S = sm._spectrum(S)
        n = len(pool.mu)
        ok = _mask(pool.inputs['valid'],(n,))
        old = set(map(int,sm.peak_indices(S)))
        if set(pool.index[pool.keep & ok]) != old:
            raise ValueError("pool anchors must come from this S")
        base = self.score(S)
        known = set(base.hits)
        residual = np.asarray([r for r in self.reference_cm if r not in known],float)
        result = {k:np.full(n,np.nan) for k in ('keep','safe','utility','margin')}
        shift = [UNKNOWN]*n
        isolated = np.zeros(n,bool)
        identities = {}
        rendered, rows = [S], []
        for j in np.flatnonzero(ok):
            mu = float(pool.mu[j])
            idx = int(pool.index[j])
            detected = int(AX[idx])
            if pool.keep[j]:
                if self._covered(detected,8.) and detected in base.pred:
                    result['keep'][j] = float(detected in base.hits.values())
                continue
            cand = sm.render_line(S,mu,pool.width[j],pool.height[j],cap)
            if cand is None or cand.detected != detected:
                raise ValueError("pool/template mismatch, rebuild before labeling")
            if self.gallery is not None:
                rows.append(j)
                rendered.append(cand.spectrum)
            scored = self.score(cand.spectrum)
            # A full-axis line can disappear on actual reference support.
            if not self._covered(detected,8.) or detected not in scored.pred:
                continue
            fresh = set(scored.hits)-known
            lost = known-set(scored.hits)
            dfp = scored.fp-base.fp
            result['safe'][j] = float(bool(fresh) and not lost and dfp<=0)
            result['utility'][j] = len(fresh)-lost_cost*len(lost)-fp_cost*dfp
            if len(fresh)==1:
                identities[j] = next(iter(fresh))
            if not self._covered(mu,16.):
                continue
            candidates = residual[np.abs(residual-mu)<=16.]
            shift[j] = df.make_target(candidates-mu, supported=True)
            if len(candidates)==1:
                target = candidates[0]
                identities.setdefault(j,int(target))
                # Local physics loss only where the measured excess is isolated.
                width = float(pool.width[j])
                nearby = np.abs(self.reference_cm-mu) <= 8.+3.*width
                overlap = any(abs(mu-p)<=8.+3.*width for p in base.pred)
                isolated[j] = (nearby.sum()==1 and not overlap and
                              np.count_nonzero(self.reference_cm[nearby]==target)==1)
        w = ok.astype(float)
        counts = Counter(identities.values())
        for j,r in identities.items():
            w[j] = 1./counts[r]
        base_margin = np.nan
        if self.gallery is not None:
            margins,_ = self.gallery.values(np.asarray(rendered))
            base_margin = margins[0]
            result['margin'][rows] = margins[1:]
        result['reserve_context']=None
        if self.gallery is not None and np.isfinite(base_margin) and len(rows)>=3:
            specs=tuple((int(j),int(pool.family[j]),float(pool.mu[j]),float(pool.width[j]),
                         float(pool.height[j])) for j in rows)
            result['reserve_context']=ReserveContext(self.gallery,S.copy(),float(cap),specs,n)
        result.update(base_margin=base_margin,state=base.state,identity_weight=w,
                      line_cost=profile_cost(pool.inputs['families'],isolated,S,self.y,self.mask),
                      shift_targets=shift)
        return result

    def menu_targets(self, menu):
        """Label six rendered actions independently. Invalid slots remain masked."""
        valid = _mask(menu.allowed,(6,))
        if not valid[0]:
            raise ValueError("S missing")
        ref = self.reference_cm
        hits = np.zeros((6,len(ref)),bool)
        fp = np.zeros(6,int)
        ret = np.full(6,np.nan)
        for j in np.flatnonzero(valid):
            a = self.score(menu.spectra[j])
            hits[j] = np.isin(ref,list(a.hits))
            fp[j] = a.fp
        if self.gallery is not None:
            _,ret[valid] = self.gallery.values(menu.spectra[valid])
        return dict(valid=valid,fp=fp,hits=hits,retrieval=ret,
                    reference_cm=ref.copy(),ref_mask=np.ones(len(ref),bool))


def batch_targets(rows, size=None, view_weight=None):
    """Pad proposal labels exactly as wide_pool.batch_inputs pads family rows."""
    rows = list(rows)
    if not rows:
        raise ValueError("empty label batch")
    lengths = [len(row["shift_targets"]) for row in rows]
    size = max(lengths) if size is None else int(size)
    if size < max(lengths):
        raise ValueError("cannot truncate proposal targets")
    out = {}
    for k in ('keep','safe','utility','margin','identity_weight','line_cost'):
        shape = (len(rows),size)+((17,) if k=='line_cost' else ())
        a = np.full(shape,0. if k=='identity_weight' else np.nan)
        for i,(r,n) in enumerate(zip(rows,lengths)):
            a[i,:n]=r[k]
        out[k]=a
    for k in ('state','base_margin'):
        out[k] = np.asarray([r[k] for r in rows])
    out['reserve_context'] = tuple(r.get('reserve_context') for r in rows)
    out['shift_targets'] = [t for r,n in zip(rows,lengths)
                            for t in list(r['shift_targets'])+[UNKNOWN]*(size-n)]
    if view_weight is not None:
        out['view_weight'] = np.asarray(view_weight,float)
    return out


def panel_targets(species, rows):
    """Return kwargs for DecisionPanel from N specimens × [clean, four degraded]."""
    if not len(rows) or len(species)!=len(rows) or any(len(x)!=5 for x in rows):
        raise ValueError("need all five views of each training specimen")
    width = max(len(view['reference_cm']) for sp in rows for view in sp)
    ref_mask = np.zeros((len(rows),width),bool)
    hits = np.zeros((len(rows),5,6,width),bool)
    for i,block in enumerate(rows):
        ref = block[0]['reference_cm']
        ref_mask[i,:len(ref)]=True
        for c,row in enumerate(block):
            if not np.array_equal(ref,row['reference_cm']):
                raise ValueError("identity ordering differs between views")
            if c and not np.isnan(row['retrieval']).all():
                raise ValueError("retrieval on a degraded view")
            hits[i,c,:,:len(ref)] = row['hits']
    result = {k:np.asarray([[v[k] for v in b] for b in rows])
              for k in ('valid','fp','retrieval')}
    return dict(species=np.asarray(species),hits=hits,ref_mask=ref_mask,**result)
