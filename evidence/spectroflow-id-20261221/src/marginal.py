"""Training outcomes for a single, frozen, legal ADD_3 competition.

No reference-dependent filtering. Only train-side, cross-fitted menus and
geometry_labels.training_gallery() are allowed. Never use these functions in
forward(), inference, or candidate generation. All choices compete against the
same existing menu, not one another. Hit identities are reference bins, not
predicted peak coordinates. Inputs are the actual post-shift rendered spectra.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
if __package__:
    from . import geometry_labels as gl
else:
    import geometry_labels as gl

NAMES = ('safe_gain', 'rescue', 'harm', 'contrast')


def _match(rr, pp, lookup):
    """Exactly the set (packed bits) of reference indices hit in this run."""
    bits = 0
    for p in pp:
        mark = lookup[p]
        if mark < 0:
            # An ambiguous prediction can move the optimal assignment even
            # when the cardinality stays fixed. Preserve the frozen tie rule.
            delta = np.abs(rr[:, None] - pp[None, :])
            i, j = linear_sum_assignment(np.where(
                delta <= 4, delta / 4., min(delta.shape) + 1.))
            return sum(1 << int(k) for k in rr[i[delta[i, j] <= 4]])
        bits |= mark
    # Every prediction admits at most one reference. All references with
    # any eligible prediction must therefore be hit in every maximum matching.
    return bits


def _geometry(lab, spectra):
    """Re-detect every changed continuous run. Skip RMSE, never approximate."""
    hits = [0] * len(spectra)
    counts = np.zeros(len(spectra), dtype=int)
    for lo, hi, rr in lab.sections:
        lookup = [0] * 625
        for r in rr:
            for p in range(max(lo, r-4), min(hi, r+5)):
                lookup[p] = -1 if lookup[p] else 1 << int(r)
        run = spectra[:, lo:hi]
        rows = np.flatnonzero((run != run[0]).any(axis=1))
        pp = lo + gl.sm._peaks(run[0])[0]
        base = _match(rr, pp, lookup)
        counts += len(pp)
        if base:
            hits = [h | base for h in hits]
        cache = {pp.tobytes(): base}
        for i in rows:
            pred = lo + gl.sm._peaks(run[i])[0]
            key = pred.tobytes()
            if key not in cache:
                cache[key] = _match(rr, pred, lookup)
            # Runs have disjoint identities. Remove just this run's base hits.
            hits[i] = (hits[i] ^ base) | cache[key]
            counts[i] += len(pred) - len(pp)
    return hits, counts


def _batch(rows):
    if not isinstance(rows, np.ndarray):
        rows = list(rows)
    x = np.asarray(rows, dtype=float)
    if x.shape == (0,):
        return np.empty((0, 625))
    if x.ndim != 2 or x.shape[1] != 625 or not np.isfinite(x).all():
        raise ValueError("expected rows of finite 625-point rendered spectra")
    return x


def targets(lab, prefix, choices):
    """Return [M,4] training labels in NAMES order, using the actual menu.

    prefix=[K, ...valid T, SUP, ADD1, ADD2]; choices=remaining valid ADDs.
    Caller supplies the legal list, respecting family, alias and split rules.
    Reference outcome is restricted to observed segments as in Labeler.score.
    Without a legal gallery only rescue is undefined (NaN). The signed
    contrast is a ranking surrogate, continuous in finite retrieval margins
    at fixed peak matches. It is not an endpoint or a calibrated probability.
    """
    if not isinstance(lab, gl.Labeler):
        raise TypeError("expected training-only geometry_labels.Labeler")
    a, b = _batch(prefix), _batch(choices)
    n = len(a)
    if not 1 <= n <= 5:
        raise ValueError("prefix must contain K and at most four other slots")
    if not len(b):
        return np.empty((0, len(NAMES)))
    x = np.concatenate((a, b))
    hits, n_pred = _geometry(lab, x)
    tp = np.array([h.bit_count() for h in hits])
    fp = n_pred - tp
    den = n_pred + len(lab.reference_cm)
    f1 = np.divide(2.*tp, den, out=np.ones(len(x)), where=den > 0)
    covered = 0
    for h in hits[:n]:
        covered |= h
    novel = np.array([bool(h & ~covered) for h in hits[n:]])
    lost = np.array([(hits[0] & ~h).bit_count() for h in hits])
    harm = (lost > 0) | (fp > fp[0])
    utility = f1 - .1 * lost / max(1, tp[0]) - .1 * fp / (1. + fp)
    rescue = np.full(len(b), np.nan)
    if lab.gallery is not None:
        margin, score = lab.gallery.values(x)
        correct = score > .5  # Includes the original stable tie policy.
        harm |= correct[0] & ~correct
        rescue[:] = (~correct[:n].any()) & correct[n:] & ~harm[n:]
        # A zero-norm query has no direction and cannot retrieve.
        utility += .125 * np.nan_to_num(1. + np.tanh(8.*margin), nan=0.)
    contrast = utility[n:] - utility[:n].max()
    return np.column_stack((novel & ~harm[n:], rescue, harm[n:], contrast))
