"""NumPy reference for a frozen split-conformal side track and simulated complete IR.

One row of VOI counts is [TP, FP, truth], as in d814c5b (truth = TP + FN).
Only complete before/after spectra scored against the same targets may be paired.
Labels and post-restoration changes are never priority features at inference.
All bootstrap intervals here describe a fixed predictor and the recorded panel.
"""
from fractions import Fraction
from itertools import combinations
from math import ceil, comb

import numpy as np

COLUMNS = ("macro_f1", "macro_fp", "total_fp", "total_tp")


def _ids(values, name, n=None):
    a = np.asarray(values)
    if (a.ndim != 1 or not a.size or (n is not None and len(a) != n)
            or any(v is None or not str(v).strip() or
                   (isinstance(v, (float, np.floating)) and not np.isfinite(v)) for v in a)):
        raise ValueError(f"invalid {name} IDs or length")
    return a.astype(str)


def conformal_quantile(scores, alpha):
    """Return one-based rank and threshold. +inf is a valid score or sentinel."""
    a = Fraction(str(alpha))
    x = np.asarray(scores, float)
    if not 0 < a < 1 or x.ndim != 1 or np.isnan(x).any() or (x < 0).any():
        raise ValueError("need 0 < alpha < 1 and nonnegative scores")
    k = ceil((len(x) + 1) * (1 - a))
    return k, float(np.sort(np.append(x, np.inf))[k - 1])


def _scores(species, error):
    x = np.asarray(error, float)
    if x.shape != species.shape or np.isnan(x).any() or (x < 0).any():
        raise ValueError("one nonnegative error per reference target, +inf for miss")
    names, ids = np.unique(species, return_inverse=True)
    ids = ids.ravel()
    all_max = np.full(len(names), -np.inf)
    match_max = all_max.copy()
    np.maximum.at(all_max, ids, x)
    good = np.isfinite(x)
    np.maximum.at(match_max, ids[good], x[good])
    return match_max[np.isfinite(match_max)], all_max


def _rate(mask):
    return float(np.mean(mask)) if len(mask) else np.nan


def split_conformal(cal_species, cal_error, test_species, test_error, *, fit_species, alpha=.1):
    """Evaluate two distinct species-level max-score rules on nonempty target sets.

    Each reference target has one row. Use abs(error)/positive frozen scale for
    a predeclared wide one-to-one association, +inf for a miss. Never truncate to
    evaluation hits (e.g. +/-8). Supply ALL upstream training, tuning and donor
    species as fit_species. Check data lineage and freeze the entire predictor,
    matching rule, scales and target construction before calibration. No refit.

    Under exchangeable species, split coverage is marginal for one new species.
    'matched' concerns all matched targets within a species conditional on >=1
    match, assuming exchangeability in that stratum. This stratum depends on
    truth and cannot be selected at deployment. 'joint' includes every target.
    If q=inf, formal coverage requires returning the entire outcome space,
    including misses. It gives no detection guarantee. detected_coverage always
    counts misses as failures, even at infinity, and has no such guarantee.
    The joint coverage at the matched threshold is also purely descriptive.
    """
    fit, cal, test = (_ids(x, label) for label, x in
                      zip(("fit", "cal", "test"), (fit_species, cal_species, test_species)))
    if set(fit) & (set(cal) | set(test)) or set(cal) & set(test):
        raise ValueError("fit, calibration and test species must be disjoint")
    calibration = _scores(cal, cal_error)
    evaluation = _scores(test, test_error)
    report = {"alpha": float(alpha), "n_cal_species": len(calibration[1]),
              "n_test_species": len(evaluation[1]), "n_test_targets": len(test),
              "n_test_misses": int(np.isposinf(np.asarray(test_error, float)).sum())}
    for key, x, y in zip(("matched", "joint"), calibration, evaluation):
        k, q = conformal_quantile(x, alpha)
        report[key] = dict(n_cal=len(x), n_test=len(y), rank=k, q=q,
                           full_set=bool(np.isinf(q)), formal_coverage=_rate(y <= q),
                           detected_coverage=_rate(np.isfinite(y) & (y <= q)))
    all_test = evaluation[1]
    report["joint_detected_at_matched_q"] = _rate(
        np.isfinite(all_test) & (all_test <= report["matched"]["q"]))
    return report


def _pair(now, after):
    panels = []
    for x in (now, after):
        a = np.asarray(x, float)
        if (a.ndim != 2 or a.shape[1] != 3 or not len(a) or not np.isfinite(a).all()
                or (a < 0).any() or (a != np.floor(a)).any() or (a[:, 0] > a[:, 2]).any()):
            raise ValueError("expected nonnegative integer [tp, fp, truth] with tp <= truth")
        panels.append(a.astype(np.int64))
    a, b = panels
    if not np.array_equal(a[:, 2], b[:, 2]):
        raise ValueError("different reference counts or panel lengths")
    return a, b


def directed_events(now, after):
    """Per-view labels for paired OOF training or diagnostics. Deltas are signed
    net counts. Recovering simultaneous identity gains/losses needs matched IDs.
    """
    a, b = _pair(now, after)
    miss, later = a[:, 0] == 0, b[:, 0] == 0
    dt = b[:, 0] - a[:, 0]
    return dict(zero_hit=miss, false_only=miss & (a[:, 1] > 0),
                zero_to_hit=miss & ~later, hit_to_zero=~miss & later,
                hit_to_more=(~miss & (dt > 0)), hit_to_fewer=(~later & (dt < 0)),
                delta_tp=dt, delta_fp=b[:, 1] - a[:, 1])


def _resample(folds, draws, seed):
    """First row gives the observed panel. Other rows are distinct cluster copies."""
    if not isinstance(draws, (int, np.integer)) or draws < 0 or seed is None:
        raise ValueError("need nonnegative draws and a fixed seed")
    rng = np.random.default_rng(seed)
    w = np.ones((draws + 1, len(folds)), dtype=np.int64)
    for f in np.unique(folds):
        g = np.flatnonzero(folds == f)
        w[1:, g] = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=draws)
    return w


def paired_species_interval(species, fold, difference, *, draws=10000, seed=2026, alpha=.05):
    """One row per species, paired model minus baseline, columns are endpoints.
    Average scenarios *within* species first. For fixed equal-weight means only.
    Do not use this function on VOI scores, which require queue reranking.
    """
    sp = _ids(species, "species")
    f = _ids(fold, "fold", len(sp))
    d = np.asarray(difference, float)
    if (len(set(sp)) != len(sp) or d.ndim not in (1, 2) or len(d) != len(sp)
            or not np.isfinite(d).all() or draws < 1 or not 0 < alpha < 1):
        raise ValueError("need one finite difference per species and valid draws, alpha")
    ix = np.lexsort((sp, f))
    means = _resample(f[ix], draws, seed) @ d[ix] / len(sp)
    lo, hi, upper = np.quantile(means[1:], [alpha/2, 1-alpha/2, 1-alpha], axis=0)
    return dict(estimate=means[0], lo=lo, hi=hi, upper_one_sided=upper)


def _metrics(counts, n):
    tp, fp, truth = counts
    den = tp + fp + truth
    return np.array([2 * tp / den if den else 1., fp / n, fp, tp])


def _hypergeom(total, take, t):
    """P(r of t local slots selected among take out of total tied slots).
    Rows with total < t have no copy of that species and carry zero weight.
    """
    prob = np.zeros((len(total), t + 1))
    valid = total >= t
    T, K = total[valid], take[valid]
    for r in range(t + 1):
        p = np.full(len(T), float(comb(t, r)))
        for j in range(t):
            # C(t,r) (K)_r (T-K)_(t-r) / (T)_t, using falling factorials.
            p *= (K-j if j < r else T-K-(j-r)) / (T-j)
        prob[valid, r] = p
    return prob


def _queue(groups, now, after, priority, weights, fractions):
    """Rerank every resampled panel. Only enumerate subsets tied locally.
    Sum expectations across copies by linearity, even though tied draws depend.
    """
    levels, lev = np.unique(-priority, return_inverse=True)
    lev = lev.ravel()
    L, G = len(levels), len(groups)
    hist = np.zeros((G, L), dtype=np.int64)
    step = np.zeros((L+1, G, 4))
    edges = [[] for _ in levels]
    delta = after - now
    for g, rows in enumerate(groups):
        counts = now[rows].sum(axis=0)
        n = len(rows)
        step[0, g] = _metrics(counts, n)
        for e in np.unique(lev[rows]):
            tied = rows[lev[rows] == e]
            t = len(tied)
            hist[g, e] = t
            effects = np.zeros((t+1, 4))
            base = _metrics(counts, n)
            for r in range(1, t+1):
                for subset in combinations(tied, r):
                    effects[r] += _metrics(counts + delta[list(subset)].sum(axis=0), n) - base
                effects[r] /= comb(t, r)
            edges[e].append((g, t, effects))
            step[e+1, g] = effects[-1]
            counts += delta[tied].sum(axis=0)
    above = step.cumsum(axis=0)
    cdf = (weights @ hist).cumsum(axis=1)
    out = {}
    for frac in fractions:
        # Nearest integer, half up, at least one per non-empty queue (legacy).
        k = np.maximum(1, np.floor(cdf[:, -1]*frac + .5 + 1e-10).astype(int))
        edge = (cdf < k[:, None]).sum(axis=1)
        result = np.zeros((len(weights), 4))
        for e in np.unique(edge):
            ix = np.flatnonzero(edge == e)
            prev = cdf[ix, e-1] if e else 0
            total, take = cdf[ix, e] - prev, k[ix] - prev
            w = weights[ix]
            val = w @ above[e]
            cache = {}
            for g, t, effects in edges[e]:
                if t not in cache:
                    cache[t] = _hypergeom(total, take, t)
                val += w[:, g, None] * (cache[t] @ effects)
            result[ix] = val
        out[frac] = result
    return out


class _Panel(dict):
    """Dictionary with pairing information for combining degradation conditions."""


def voi_one(species, fold, now, after, priority, *, mode="global", fractions=(.10, .25, .50),
            draws=0, seed=2026, specimen=None):
    """Evaluate ONE degradation, one frozen predictor, one descending priority.
    Supply unique specimen IDs for panel checks. For the 160-item study the
    global quotas are 16/40/80. Within-fold quotas are 4/10/20 per 40. Random
    has the same quotas and is integrated exactly, as are cutoff ties. Costs
    are one per restored specimen. Each species belongs to exactly one fold.
    For each fraction, keys policy/random/delta give [observed, bootstrap ...]
    x COLUMNS matrices. Delta = policy minus same-predictor random. Set
    draws=10000 for percentile intervals, e.g. np.quantile(out[.25]["delta"]
    [1:], [.025, .975], axis=0). Pool no rows across conditions here.
    """
    a, b = _pair(now, after)
    sp = _ids(species, "species", len(a))
    f = _ids(fold, "fold", len(a))
    sid = None if specimen is None else _ids(specimen, "specimen", len(a))
    rank = np.asarray(priority, float)
    fractions = tuple(float(q) for q in fractions)
    if (mode not in ("global", "within_fold") or rank.shape != (len(a),)
            or not np.isfinite(rank).all() or not fractions or len(set(fractions)) != len(fractions)
            or not all(0 < q <= 1 for q in fractions)):
        raise ValueError("invalid mode, scores or budget fractions")
    if sid is not None and len(set(sid)) != len(sid):
        raise ValueError("duplicate specimen, supply one degradation at a time")
    pairs = sorted(set(zip(f, sp)))
    if len(pairs) != len(set(sp)):
        raise ValueError("species straddles folds")
    folds = np.array([p[0] for p in pairs])
    groups = [np.flatnonzero(sp == s) for _, s in pairs]
    weights = _resample(folds, draws, seed)
    blocks = ([np.arange(len(groups))] if mode == "global" else
              [np.flatnonzero(folds == v) for v in np.unique(folds)])
    out = _Panel({q: {} for q in fractions})
    ids = sid if sid is not None else [""] * len(a)
    out.signature = (mode, fractions, draws, seed, sorted(zip(f, sp, ids, a[:, 2])))
    for key, scores in (("policy", rank), ("random", np.zeros_like(rank))):
        values = {q: np.zeros((draws+1, 4)) for q in fractions}
        for ix in blocks:
            partial = _queue([groups[j] for j in ix], a, b, scores, weights[:, ix], fractions)
            for q in fractions:
                values[q] += partial[q]
        for q in fractions:
            values[q][:, :2] /= len(groups)
            out[q][key] = values[q]
    for q in fractions:
        out[q]["delta"] = out[q]["policy"] - out[q]["random"]
    return out


def combine_voi(*results):
    """Pass one voi_one result per condition with same cohort, policy, seed and
    predictor. Average macro metrics equally over conditions, sum raw counts.
    Conditions must share specimen/target composition and bootstrap sampling.
    """
    if not results or any(r.signature != results[0].signature for r in results):
        raise ValueError("unpaired VOI panels")
    scale = np.array([1 / len(results), 1 / len(results), 1., 1.])
    return {q: {key: sum(r[q][key] for r in results)*scale for key in results[0][q]}
            for q in results[0]}
