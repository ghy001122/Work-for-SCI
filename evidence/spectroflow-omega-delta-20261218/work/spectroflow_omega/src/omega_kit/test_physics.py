"""Run python -B kit/test_physics.py -v. No historical labels or network needed."""
import unittest

import numpy as np

if __package__:
    from . import physics as p
else:
    import physics as p


def spectrum(*spikes):
    y = np.zeros(625, np.float32)
    for index, amplitude in spikes:
        y[index] = amplitude
    return y


class GraphTests(unittest.TestCase):
    def test_signed_states_duplicate_species_and_scope(self):
        obs = [[1, -1, -1, 0, 1], [0, 0, -1, 0, 0]]
        panel = p.collapse_species(obs, [1, 1, 2, 0, 1], 4)
        np.testing.assert_array_equal(panel, [[0, 1, -1, 0], [0, 0, -1, 0]])
        g = p.cooccurrence(panel, [1, 1, 1, 0], [300, 500])
        self.assertEqual(g.support[0, 1], 1)
        self.assertAlmostEqual(g.weight[0, 1], np.log(3.)/11.)
        with self.assertRaises(ValueError):
            p.cooccurrence(panel, [1, 0, 1, 0], [300, 500])
        with self.assertRaises(ValueError):
            p.cooccurrence([[0, 2]], [1, 1], [300])

    def test_unknown_distinguished_from_zero_weight_and_invalid(self):
        panel = [[1, 1, -1, -1, 0], [1, -1, 1, -1, 0], [0, 0, 0, 0, 1],
                 [1, 1, -1, -1, 0], [1, 1, -1, -1, 0], [0, 0, 0, 0, 0]]
        g = p.cooccurrence(panel, np.ones(5, bool), [300, 500, 700, 316, 900, np.nan],
                           family=[0, 1, 2, 3, 0, 5], valid=[1, 1, 1, 1, 1, 0], lam=0.)
        self.assertTrue(g.allowed[0, 1])
        self.assertEqual(g.weight[0, 1], 0.)
        self.assertTrue(g.unknown[0, 2])
        self.assertFalse(g.allowed[0, 2])
        self.assertFalse(g.unknown[0, 3] or g.allowed[0, 3])
        self.assertFalse(g.unknown[4:].any() or g.allowed[4:].any())
        self.assertFalse(np.diag(g.unknown | g.allowed).any())
        self.assertFalse((g.unknown & g.allowed).any())
        self.assertTrue(np.isfinite(g.weight).all())

    def test_shrinkage_and_separate_messages(self):
        c = [300, 500, 700, 900]
        panel = [[1, -1, 0], [1, -1, 0], [-1, 1, 0], [0, 0, 1]]
        g = p.cooccurrence(panel, [1, 1, 1], c)
        np.testing.assert_allclose(g.weight[0], np.log(9.)*np.array([0, 1, -1, 0])/6)
        pos, neg = p.signed_messages(g, np.array(c)[:, None])
        self.assertAlmostEqual(pos[0, 0], 500)
        self.assertAlmostEqual(neg[0, 0], 700)
        self.assertEqual(pos[3, 0], 0.)
        self.assertEqual(neg[3, 0], 0.)


class ObservabilityTests(unittest.TestCase):
    def test_ir_contiguous_window_cutoff_and_gaps(self):
        x = np.arange(1814, dtype=float)
        mask = np.ones(1814, bool)
        mask[[20, 50, 80, 81]] = False
        art = np.zeros_like(mask)
        art[[50, 80]] = True
        x[~mask] = np.nan
        c = [300, 374, 382, p.IR[16], p.IR[50], p.IR[80], 0]
        v = [1, 1, 1, 1, 1, 1, 0]
        w = p.ir_windows(x, mask, c, valid=v, artificial=art)
        self.assertEqual(w.reasons.tolist(),
                         ["cutoff", "edge", "ok", "acquisition", "artificial", "mixed", "padding"])
        np.testing.assert_array_equal(w.windows[2], np.arange(9))
        self.assertEqual(w.windows[~w.valid].sum(), 0.)
        x[~mask] = 1.e8
        np.testing.assert_array_equal(w.windows, p.ir_windows(x, mask, c, valid=v).windows)
        with self.assertRaises(ValueError):
            p.ir_windows(x, mask, c, valid=v, artificial=~art)

    def test_shift_bounds(self):
        b = p.shift_bounds([180, 181.5, 900, 1428, np.nan], [1, 1, 1, 1, 0])
        np.testing.assert_equal(b, [[0, 8], [-1.5, 8], [-8, 8], [-8, 0], [0, 0]])


class ProtectionTests(unittest.TestCase):
    def setUp(self):
        self.s = spectrum((50, .18), (100, .10), (200, .17))
        self.b = np.repeat(self.s[None, :], 8, axis=0)
        self.b[0, 100] = 0.                  # T1
        self.b[1, 101] = .25                 # T1, displaced by 1 grid point
        self.b[1, 100] = 0.
        self.b[2, [100, 200]] = 0.           # loses two weak peaks
        self.b[3, [50, 51]] = [0., .20]      # loses a strong peak
        self.b[4] = 0.                       # empty
        self.b[5, 300] = .15                 # T0
        self.b[6] = self.b[5]                # exact alias
        # b[7] aliases K

    def test_exact_coordinate_protection_and_aliases(self):
        pool = p.alt_pool(self.s, self.b, residual=self.b[5])
        self.assertEqual([a.pool for a in pool], ["T1", "T1", "T0"])
        self.assertEqual(pool[1].removed, (100,))
        self.assertEqual(pool[1].added, (101,))
        self.assertAlmostEqual(pool[1].lost_prominence, .10)
        self.assertEqual(pool[2].aliases, ("G7", "D", "Sprime"))
        self.assertEqual(len(p.alt_pool(spectrum(), np.zeros_like(self.b))), 0)
        empty = np.zeros_like(self.b)
        empty[0, 30] = .20
        self.assertEqual(p.alt_pool(spectrum(), empty)[0].pool, "T0")

    def test_t1_competition_and_zero_padding(self):
        def utility(alt):
            return -1. if alt.source == "Q2" else -3.
        menu = p.build_menu(self.s, self.b, [], .18, utility)
        self.assertEqual(menu.actions[1].alt.source, "Q2")
        self.assertEqual(menu.actions[1].alt.pool, "T1")
        self.assertEqual(menu.valid.tolist(), [True, True, False, False, False])
        self.assertFalse(menu.spectra[~menu.valid].any())
        self.assertEqual(p.choose_slot(menu, [0., -1., 99., np.nan, 20.]), 0)
        strict = p.build_menu(self.s, self.b, [], .18, utility, allow_t1=False)
        self.assertEqual(strict.actions[1].alt.source, "G7")
        tie = p.build_menu(self.s, self.b, [], .18, lambda alt: 1.)
        self.assertEqual(tie.actions[1].alt.pool, "T0")
        with self.assertRaises(ValueError):
            p.build_menu(self.s, self.b, [], .18, lambda alt: np.nan)


class RenderingTests(unittest.TestCase):
    def setUp(self):
        self.s = spectrum()
        self.b = np.zeros((8, 625), np.float32)

    def test_stable_peaks_and_illegal_geometry(self):
        s = spectrum((10, .2), (12, .2), (14, .15), (20, .09))
        np.testing.assert_equal(p.peak_indices(s), [10, 14])
        self.assertIsNone(p.render_line(s, 200., 8., .12, .18))
        self.assertIsNone(p.render_line(s, 500., 8., .19, .18))
        self.assertIsNone(p.render_line(s, 500., 0., .12, .18))
        self.assertIsNone(p.render_line(s, 180., 8., .12, .18))
        y, det = p.render_line(s, 500., 8., .12, .18)
        np.testing.assert_equal(p.peak_indices(y), [10, 14, 160])
        self.assertEqual(det, 500.)
        self.assertEqual(y.dtype, np.float32)
        self.assertEqual(y[172], 0.)         # compact support, z=3

    def test_legacy_proposals(self):
        self.b[6, 163] = .05
        lines = p.legacy_lines(self.s, self.b, [500., 0.], [8., 0.], [1, 0], .18)
        self.assertEqual([x.source for x in lines], ["template", "half", "full"])
        self.assertEqual([x.center for x in lines], [500., 503., 506.])
        self.assertEqual({x.height for x in lines}, {.12})

    def test_different_families_continuous_spacing_and_ties(self):
        lines = [p.Line(k, c, 8., .12, score) for k, c, score in
                 [(1, 500., 8.), (1, 800., 7.), (2, 516., 6.),
                  (3, 516.01, 5.), (4, 532., 4.), (5, 900., 3.)]]
        m = p.build_menu(self.s, self.b, reversed(lines), .18, lambda a: 0.)
        self.assertEqual(m.names, ("K", "T", "A", "B", "C"))
        self.assertEqual(m.valid.tolist(), [True, False, True, True, True])
        self.assertEqual([a.lines[0].family for a in m.actions[2:]], [1, 3, 5])
        self.assertEqual(m.actions[3].detected, (516.,))
        self.assertEqual(p.choose_slot(m, [0., np.nan, 1., 1., .1]), 0)
        self.assertEqual(p.choose_slot(m, [0., 100., 1., 2., .1]), 3)
        self.assertTrue(m.valid[0])
        self.assertFalse(m.spectra[0].any())

    def test_cross_branch_exact_duplicates_backfill(self):
        self.b[0] = p.render_line(self.s, 500., 8., .12, .18)[0]
        lines = [p.Line(1, 500., 8., .12), p.Line(2, 600., 8., .12)]
        m = p.build_menu(self.s, self.b, lines, .18, lambda a: 0.)
        self.assertEqual(m.valid.tolist(), [True, True, True, False, False])
        self.assertEqual(m.actions[2].lines[0].family, 2)
        self.assertEqual(len({a.tobytes() for a in m.spectra[m.valid]}), 3)

    def test_ab_rechecks_combined_spectrum_without_fallback(self):
        for width, expected in [(8., True), (28., False)]:
            lines = [p.Line(k, c, width, .12) for k, c in enumerate([500., 518., 900.])]
            main = p.build_menu(self.s, self.b, lines, .18, lambda a: 0.)
            alt = p.build_menu(self.s, self.b, lines, .18, lambda a: 0., pair=True)
            self.assertTrue(main.valid[4])
            self.assertTrue(alt.valid[2] and alt.valid[3])
            self.assertEqual(alt.names, ("K", "T", "A", "B", "AB"))
            np.testing.assert_equal(main.spectra[:4], alt.spectra[:4])
            self.assertEqual(bool(alt.valid[4]), expected)
            self.assertEqual(len(p.peak_indices(alt.spectra[4])), 2 if expected else 0)


if __name__ == "__main__":
    unittest.main()
