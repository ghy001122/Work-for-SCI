"""Run python -B test_side_stats.py. Optional frozen regression:
set SF_VOI_NPZ to d814c5b/runs/voi/evaluation.npz before running.
"""
from itertools import combinations, product
import os
import unittest

import numpy as np
from numpy.testing import assert_allclose

from side_stats import (combine_voi, conformal_quantile, directed_events,
                        paired_species_interval, split_conformal, voi_one)


def brute(sp, fold, now, after, rank, mode, frac):
    """Uniform average over ALL maximum-priority allocations of exact quota."""
    blocks = ([np.arange(len(sp))] if mode == "global" else
              [np.flatnonzero(fold == f) for f in np.unique(fold)])
    optimal = []
    for block in blocks:
        k = max(1, int(len(block)*frac + .5))
        sets = list(combinations(block, k))
        totals = [sum(rank[list(s)]) for s in sets]
        optimal.append([s for s, x in zip(sets, totals) if x == max(totals)])
    rows = []
    for selected in product(*optimal):
        v = now.copy()
        ix = [i for sub in selected for i in sub]
        v[ix] = after[ix]
        scores, false = [], []
        for s in np.unique(sp):
            part = v[sp == s]
            tp, fp, truth = part.sum(0)
            den = 2*tp + fp + (truth-tp)
            scores.append(2*tp/den if den else 1.)
            false.append(fp/len(part))
        rows.append((np.mean(scores), np.mean(false), v[:, 1].sum(), v[:, 0].sum()))
    return np.mean(rows, axis=0)


class ConformalTests(unittest.TestCase):
    def test_ranks(self):
        self.assertEqual(conformal_quantile(range(1, 12), .2), (10, 10.))
        self.assertEqual(conformal_quantile(range(1, 12), .1), (11, 11.))
        self.assertEqual(conformal_quantile([3]*8, .1), (9, np.inf))
        self.assertEqual(conformal_quantile([], .1), (1, np.inf))
        self.assertEqual(conformal_quantile([1, 2, np.inf], .25), (3, np.inf))

    def test_joint_and_matched(self):
        r = split_conformal([1, 1, 2, 3, 4], [2, 5, 1, 0, np.inf],
                            [5, 5, 6, 7], [4, np.inf, 6, np.inf],
                            fit_species=[0], alpha=.25)
        self.assertEqual(r["matched"]["q"], 5)
        self.assertEqual(r["matched"]["n_cal"], 3)
        self.assertEqual(r["matched"]["n_test"], 2)
        self.assertEqual(r["matched"]["detected_coverage"], .5)
        self.assertEqual(r["joint"]["n_cal"], 4)
        self.assertEqual(r["joint"]["n_test"], 3)
        self.assertTrue(r["joint"]["full_set"])
        self.assertEqual(r["joint"]["formal_coverage"], 1)
        self.assertEqual(r["joint"]["detected_coverage"], 1/3)
        self.assertEqual(r["joint_detected_at_matched_q"], 0)
        self.assertEqual(r["n_test_misses"], 2)

    def test_finite_joint_and_empty_match(self):
        r = split_conformal([1, 2, 3, 4], [2, 3, 1, 4], [5, 5, 6], [4, np.inf, 2],
                            fit_species=[0], alpha=.2)
        self.assertEqual(r["joint"]["formal_coverage"], .5)
        self.assertEqual(r["matched"]["formal_coverage"], 1.)
        empty = split_conformal([1], [np.inf], [2], [np.inf], fit_species=[0])
        self.assertTrue(np.isnan(empty["matched"]["detected_coverage"]))
        self.assertEqual(empty["joint"]["detected_coverage"], 0)

    def test_bad_splits(self):
        for fit, cal, test, err in [(0, 1, 1, 1), (1, 1, 2, 1), (0, 1, 2, np.nan)]:
            with self.assertRaises(ValueError):
                split_conformal([cal], [err], [test], [1], fit_species=[fit])


class VOITests(unittest.TestCase):
    def setUp(self):
        self.sp = np.array([0, 0, 0, 1, 2, 2, 3, 3])
        self.f = self.sp // 2
        self.a = np.array([[1, 1, 2], [0, 2, 1], [0, 1, 1], [0, 0, 0],
                           [0, 2, 3], [0, 1, 1], [1, 0, 1], [0, 0, 2]])
        self.b = np.array([[0, 0, 2], [1, 0, 1], [0, 4, 1], [0, 1, 0],
                           [3, 1, 3], [0, 0, 1], [0, 2, 1], [1, 1, 2]])
        self.r = np.array([1, 1, 1, 1, 2, 1, 1, 0])
        self.args = (self.sp, self.f, self.a, self.b, self.r)

    def test_labels_and_input_guard(self):
        d = directed_events(self.a, self.b)
        assert_allclose(np.flatnonzero(d["zero_to_hit"]), [1, 4, 7])
        assert_allclose(np.flatnonzero(d["hit_to_zero"]), [0, 6])
        assert_allclose(d["delta_tp"], [-1, 1, 0, 0, 3, 0, -1, 1])
        assert_allclose(d["delta_fp"], [-1, -2, 3, 1, -1, -1, 2, 1])
        with self.assertRaises(ValueError):
            voi_one(*self.args, specimen=self.sp)
        with self.assertRaises(ValueError):
            voi_one(self.sp, np.arange(8), self.a, self.b, self.r)
        with self.assertRaises(ValueError):
            directed_events(self.a, self.b + [0, 0, 1])

    def test_exact_vs_enumeration(self):
        rng = np.random.default_rng(2)
        for mode in ("global", "within_fold"):
            for rank in (self.r, np.zeros(8), rng.permutation(8), rng.integers(3, size=8)):
                out = voi_one(*self.args[:-1], rank, mode=mode,
                              fractions=(.1, .25, .5, .75, 1.))
                for frac, result in out.items():
                    for key, p in (("policy", rank), ("random", np.zeros(8))):
                        ref = brute(*self.args[:-1], p, mode, frac)
                        assert_allclose(result[key][0], ref, atol=1e-12, rtol=0)

    def test_bootstrap_reranks_distinct_copies(self):
        # Reconstruct bootstrap panels independently, giving each copy its own ID.
        rng = np.random.default_rng(10)
        draws = 6
        matrix = np.hstack([rng.multinomial(2, [.5, .5], size=draws) for _ in range(2)])
        for mode in ("global", "within_fold"):
            out = voi_one(*self.args, mode=mode, draws=draws, seed=10)[.5]
            for j, multiplicity in enumerate(matrix, 1):
                copies = np.repeat(np.arange(4), multiplicity)
                indices = [np.flatnonzero(self.sp == s) for s in copies]
                new = np.repeat(np.arange(4), list(map(len, indices)))
                ix = np.concatenate(indices)
                for key, p in (("policy", self.r), ("random", np.zeros(8))):
                    ref = brute(new, self.f[ix], self.a[ix], self.b[ix], p[ix], mode, .5)
                    assert_allclose(out[key][j], ref, atol=1e-12, rtol=0)

    def test_four_conditions_and_pairing(self):
        a = voi_one(*self.args, draws=8)
        b = voi_one(*(x[::-1] for x in self.args), draws=8)
        r = combine_voi(a, b, a, b)
        for key in r[.25]:
            assert_allclose(r[.25][key], a[.25][key]*[1, 1, 4, 4], atol=1e-12)
        with self.assertRaises(ValueError):
            combine_voi(a, voi_one(*self.args, draws=8, seed=8))

    def test_paired_bounds(self):
        r = paired_species_interval([1, 2, 3], [0, 0, 1], [[1, 2], [1, 2], [7, 5]], draws=24)
        for bound in r.values():
            assert_allclose(bound, [3, 3])

    @unittest.skipUnless(os.getenv("SF_VOI_NPZ"), "optional d814c5b archive")
    def test_frozen_smooth(self):
        with np.load(os.environ["SF_VOI_NPZ"], allow_pickle=False) as z:
            d = directed_events(z["S_now"], z["S_after"][:, 0])
            self.assertEqual(d["zero_to_hit"].sum(), 126)
            self.assertEqual(d["hit_to_zero"].sum(), 39)
            pts = []
            for c in range(1, 5):
                m = z["c"] == c
                pts.append(voi_one(z["species"][m], z["fold"][m], z["S_now"][m],
                                   z["S_after"][m, 0], z["old"][m, 0],
                                   specimen=z["sid"][m], draws=10000))
        r = combine_voi(*pts)
        for q, f1, baseline in [(.10, .1727213291, .1708536913), (.25, .1916603028, .1803415858),
                                (.50, .2011001764, .1958243830)]:
            assert_allclose([r[q]["policy"][0, 0], r[q]["random"][0, 0]],
                            [f1, baseline], rtol=0, atol=1e-10)
        assert_allclose(r[.25]["delta"][0, 2:], [-14.5, -.75])
        assert_allclose(np.quantile(r[.25]["delta"][1:, 0], [.025, .975]),
                        [-.003909305071, .01754849357], rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
