"""Fit-bank-only evidence and single ADD proposals for a batch sharing one fit scope.

Import the frozen study's frozen_geometry and render modules via the caller's
PYTHONPATH. This module never needs a query target, its mask, or a score.
"""
import numpy as np
import frozen_geometry as geom
import render

AX = geom.RAMAN
WINDOW = 8.0


def _ledger(y, mask):
    """M1 records at 0.04 prominence. Width reliability follows m1.records."""
    occupied = np.zeros_like(mask)
    heights = []
    for i, (line, valid) in enumerate(zip(y, mask)):
        records = geom.peak_records(line, valid, .04)
        if not records:
            continue
        ii = np.array([p.index for p in records])
        widths = np.array([p.width for p in records])
        occupied[i, ii] = True
        for lo, hi in geom.spans(valid):
            sub = (ii >= lo) & (ii < hi)
            ids, w = ii[sub], widths[sub]
            if not len(ids):
                continue
            isolated = 2. * np.abs(ids[:, None] - ids) >= .5 * (w[:, None] + w)
            np.fill_diagonal(isolated, True)
            boundary = 2. * np.minimum(ids - lo, hi - 1 - ids)
            good = (w > 0) & np.isfinite(w) & (boundary > .5 * w) & isolated.all(1)
            heights.extend(line[ids[good]])
    # A missing height reference disables additions rather than inventing a cap.
    cap = float(np.quantile(heights, .95)) if heights else 0.
    return occupied, cap


def _evidence(centres, mask, occupied, species, selected):
    """Return complete-window negative evidence and the bounded species odds lift."""
    # For off-grid endpoints, require both bracketing samples to be observed.
    # Only actual peak grid positions within the closed interval count as hits.
    left, right = centres - WINDOW, centres + WINDOW
    a = np.searchsorted(AX, left, 'right') - 1
    b = np.searchsorted(AX, right, 'left') + 1
    inside = (a >= 0) & (b <= len(AX))
    a, b = a.clip(0, len(AX)), b.clip(0, len(AX))
    l = np.searchsorted(AX, left, 'left')
    r = np.searchsorted(AX, right, 'right')
    missing = np.pad(np.cumsum(~mask, axis=1), ((0, 0), (1, 0)))
    peaks = np.pad(np.cumsum(occupied, axis=1), ((0, 0), (1, 0)))
    covered = (missing[:, b] == missing[:, a]).T & inside[:, None]
    hit = (peaks[:, r] > peaks[:, l]).T & covered

    # Each species gets at most one vote at a centre. Never piece together
    # disconnected windows from separate specimens to establish coverage.
    def counts(rows):
        sp, idx = np.unique(species[rows], return_inverse=True)
        valid = np.zeros((len(sp), len(centres)), bool)
        positive = np.zeros_like(valid)
        np.logical_or.at(valid, idx, covered[:, rows].T)
        np.logical_or.at(positive, idx, hit[:, rows].T)
        return positive.sum(0), valid.sum(0)

    background, total = counts(np.arange(len(species)))
    p = np.zeros(len(centres), dtype=np.float32)
    off = np.zeros(selected.shape, dtype=bool)
    # selected rows are in the local, legal ledger. -1 is never indexed.
    for donors, rows in _unique_rows(selected):
        good = donors >= 0
        if not good.any():
            continue
        take = donors[good]
        indexer = np.ix_(rows, take)
        off[np.ix_(rows, good)] = covered[indexer] & ~hit[indexer]
        sp, index = np.unique(species[take], return_inverse=True)
        eligible = np.zeros((len(sp), len(rows)), bool)
        present = np.zeros_like(eligible)
        np.logical_or.at(eligible, index, covered[indexer].T)
        np.logical_or.at(present, index, hit[indexer].T)
        n, m = present.sum(0), eligible.sum(0)
        b0, m0 = background[rows], total[rows]
        log_odds = (np.log((n + .5) / (m - n + .5))
                    - np.log((b0 + .5) / (m0 - b0 + .5)))
        p[rows] = np.where((m > 0) & (m0 > 0), np.tanh(.5 * log_odds), 0.)
    return off, p


def _unique_rows(a):
    groups = {}
    for row, ids in enumerate(a):
        groups.setdefault(tuple(ids), []).append(row)
    for ids, rows in groups.items():
        yield np.asarray(ids, dtype=int), np.asarray(rows, dtype=int)


def _additions(anchor, mu, width, legal, cap):
    """Choose the first passing template, checking the exact returned float32 grid."""
    trial = np.broadcast_to(anchor[:, None], (*legal.shape, len(AX))).copy()
    ok = np.zeros_like(legal)
    if cap <= 0:
        return trial, ok
    heights = tuple(dict.fromkeys(min(cap, h) for h in (.12, .18)))
    for i, a in enumerate(anchor):
        ids = np.flatnonzero(legal[i])
        if not len(ids):
            continue
        old = set(geom.segment_indices(a, .10)[0])
        kernels = render.kernels(mu[i, ids], width[i, ids])
        for j, kernel in zip(ids, kernels):
            peak = kernel.max()
            if peak <= 0:
                continue
            for height in heights:
                y = (a + (height / peak) * kernel).astype(np.float32)
                found = geom.segment_indices(y, .10)[0]
                if len(found) != len(old) + 1 or not old.issubset(found):
                    continue
                new = next(k for k in found if k not in old)
                if abs(AX[new] - mu[i, j]) <= WINDOW:
                    trial[i, j] = y
                    ok[i, j] = True
                    break
    return trial, ok


def build(z, bank_y, bank_mask, bank_species, fit_indices):
    """Return off[B,Q,D], prior[B,Q], trial[B,Q,625] and ok[B,Q].

    All rows in z must have the same allowed fit_indices. The caller enforces
    disjointness by species between that scope and the query rows. bank_* are
    indexed by global specimen id. No query ids are needed here.
    """
    fit = np.asarray(fit_indices)
    if fit.ndim != 1 or (fit.size and fit.dtype.kind not in 'iu'):
        raise ValueError('fit_indices must contain global integer row ids')
    fit = np.unique(fit.astype(np.int64))
    if np.any(fit < 0) or np.any(fit >= min(len(bank_y), len(bank_mask), len(bank_species))):
        raise ValueError('fit row outside bank')
    donor = np.asarray(z['donor'])
    if donor.dtype.kind not in 'iu' or not np.all((donor == -1) | np.isin(donor, fit)):
        raise ValueError('donor outside fit scope, only -1 may denote padding')
    mu, w = np.asarray(z['mu'], float), np.asarray(z['w'], float)
    active = np.asarray(z['valid'], bool)
    B, Q = active.shape
    anchor = np.asarray(z['anchor'], np.float32)
    member = np.asarray(z['member_ok'], bool)
    if (donor.ndim != 2 or donor.shape[0] != B or member.shape != (B, Q, donor.shape[1])
            or anchor.shape != (B, len(AX)) or mu.shape != active.shape or w.shape != active.shape):
        raise ValueError('invalid scope batch dimensions')
    if not np.isfinite(anchor).all():
        raise ValueError('non-finite anchor')
    if not np.all((mu[active] >= AX[0]) & (mu[active] <= AX[-1])):
        raise ValueError('invalid active family centre')
    # Only legal fit rows are read. Bank labels are used solely to cap one vote per species.
    y = np.stack([bank_y[int(i)] for i in fit]) if len(fit) else np.empty((0, len(AX)))
    mask = (np.stack([bank_mask[int(i)] for i in fit]).astype(bool)
            if len(fit) else np.empty((0, len(AX)), bool))
    species = np.asarray([bank_species[int(i)] for i in fit])
    if y.shape != (len(fit), len(AX)) or mask.shape != y.shape or not np.isfinite(y[mask]).all():
        raise ValueError('invalid observed fit bank')
    occupied, cap = _ledger(y, mask)
    off = np.zeros(member.shape, bool)
    prior = np.zeros(active.shape, np.float32)
    if active.any() and len(fit):
        rows, cols = np.nonzero(active)
        local = np.where(donor == -1, -1, np.searchsorted(fit, donor))
        neg, lift = _evidence(mu[active], mask, occupied, species, local[rows])
        off[rows, cols] = neg & ~member[active]
        prior[rows, cols] = lift
    eligible = active & (w > 0) & np.isfinite(w) & (donor >= 0).any(1)[:, None]
    trial, ok = _additions(anchor, mu, w, eligible, cap)
    return dict(off=off, prior=prior, trial=trial, ok=ok)


def trial_evidence(z,pool,expert_ids,bank_species,fit_indices):
    """Per-trial prediction features. IDs used only to de-duplicate sources.
    expert_ids [B,3] same global specimen numbering as z['donor']; -1 for absent.
    Return 7 real features, never lookup any query's species or Raman.
    """
    a=z['anchor']
    donors=np.asarray(z['donor'])
    n,q=z['mu'].shape
    e=np.asarray(expert_ids)
    if (e.shape!=(n,3) or e.dtype.kind not in 'iu' or
            not np.all((e==-1)|np.isin(e,fit_indices)) or
            not np.all((donors==-1)|np.isin(donors,fit_indices))):
        raise ValueError('Invalid source id')
    sp={int(i):bank_species[int(i)] for i in fit_indices}
    out=np.zeros((n,q,7),np.float32)
    for i in range(n):
        old=set(geom.segment_indices(a[i],.10)[0])
        positions=[AX[geom.segment_indices(y,.10)[0]] for y in z['ys'][i]]
        positions=np.concatenate(positions)
        known={sp[j] for j in e[i] if j>=0}
        other=np.asarray([j>=0 and sp[j] not in known for j in donors[i]])
        for j in np.flatnonzero(pool['ok'][i]):
            after=pool['trial'][i,j]
            found=set(geom.segment_indices(after,.10)[0])
            if not old.issubset(found) or len(found)!=len(old)+1:
                raise ValueError('violates the one-line proposal contract')
            peak=AX[next(iter(found-old))]
            on=z['member_ok'][i,j]
            m=z['members'][i,j]
            near=on&(np.abs(m[:,0]-peak)<=8.)
            if not np.any(on):raise ValueError('orphan peak family')
            h=(after-a[i]).max()
            vmax=m[on,2].max()
            distance=np.min(np.abs(positions-peak),initial=32.)
            out[i,j]=[(peak-z['mu'][i,j])/8.,distance/32.,
                      (near&other).sum()/max(1,on.sum()),(near&other).sum()/12.,
                      np.log1p(h/max(vmax,.04)),float(vmax<.10),float(near.sum()/on.sum())]
    if not np.isfinite(out).all():raise ValueError('nonfinite evidence')
    return out
