"""python -B kit/test_shift_targets.py -v. Isolated reference spikes for fit-only checks."""
import unittest
import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .physics import AXIS, Line, peak_indices
    from .shift_targets import shift_targets
else:
    from physics import AXIS, Line, peak_indices
    from shift_targets import shift_targets


class SpikeTruth:
    """Test double only. Synthetic peaks never straddle a missing interval."""
    def __init__(self, *refs):
        self.refs = np.asarray(refs)
        self.mask = np.ones(len(AXIS), bool)

    def evaluate(self, y, details):
        peaks = AXIS[peak_indices(y)]
        diff = abs(self.refs[:, None] - peaks[None, :])
        ii, jj = linear_sum_assignment(np.where(diff <= 8., diff, 1.e5))
        hits = [(self.refs[i], peaks[j]) for i, j in zip(ii, jj) if diff[i, j] <= 8.]
        return None, hits, None


def labels(centers, refs, s=None):
    templates = [Line(i, c, 8., .12) for i, c in enumerate(centers)]
    return shift_targets(np.zeros(625) if s is None else s, templates, .18, SpikeTruth(*refs))


class ShiftTests(unittest.TestCase):
    def test_offset_targets_are_true_positions_not_best_grid_step(self):
        y = labels([501., 700.], [506., 722.])
        np.testing.assert_array_equal(y.reach_known, [True, True])
        np.testing.assert_array_equal(y.reachable, [True, False])
        np.testing.assert_array_equal(y.shift_known, [True, False])
        self.assertEqual(y.shift_target[0], 5.)
        self.assertEqual(y.reason.tolist(), ["ok", "no_increment"])
        self.assertEqual(y.tested[0], 9)

    def test_ambiguous_competing_and_outside_targets(self):
        y = labels([500., 700., 710., 900.], [492., 508., 704., 914.])
        self.assertTrue(y.reachable.all())
        self.assertFalse(y.shift_known.any())
        self.assertEqual(y.reason.tolist(), ["multiple_targets", "shared_target",
                                            "shared_target", "outside_bounds"])

    def test_missing_absent_and_preexisting(self):
        t = SpikeTruth(500.)
        t.mask[(AXIS >= 480.) & (AXIS <= 520.)] = False
        q = Line(0, 500., 8., .12)
        y = shift_targets(np.zeros(625), [q, Line(1, 700., 8., .03)], .18, t)
        self.assertFalse(y.reach_known.any())
        self.assertEqual(y.reason.tolist(), ["unknown_support", "no_legal"])
        s = np.zeros(625)
        s[160] = .25
        self.assertFalse(labels([510.], [500.], s).reachable[0])
        with self.assertRaises(ValueError):
            shift_targets(s, [q, q], .18, t)

    def test_incomplete_support_excluded_from_regression(self):
        t = SpikeTruth(500.)
        t.mask[156] = False
        y = shift_targets(np.zeros(625), [Line(0, 500., 8., .12)], .18, t)
        self.assertTrue(y.reach_known[0] and y.reachable[0])
        self.assertFalse(y.shift_known[0])
        self.assertEqual(y.reason[0], "incomplete_support")

    def test_in_tolerance_success_but_true_center_merges_with_anchor(self):
        s = np.zeros(625)
        s[156] = .25
        y = labels([500.], [492., 500.], s)
        self.assertTrue(y.reachable[0])
        self.assertFalse(y.shift_known[0])
        self.assertEqual(y.reason[0], "target_not_renderable")


if __name__ == "__main__":
    unittest.main()
