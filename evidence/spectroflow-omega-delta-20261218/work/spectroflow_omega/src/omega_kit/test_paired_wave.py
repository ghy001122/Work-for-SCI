"""纯合成单元测试。无外部数据，不作为研究结果。"""
import unittest

import numpy as np

if __package__:
    from . import paired_wave as pw
else:
    import paired_wave as pw


def signal(*centres):
    z = np.zeros(625)
    z[list(centres)] = 1.
    return z


def obs(wave, y, sid="test", species="synthetic", mask=None):
    return dict(specimen_id=sid, species=species, observation_id=f"00{sid}-{wave}",
                wave=wave, y=y, mask=np.ones(625, bool) if mask is None else mask)


def one(a, b, p, mask=None):
    return pw.analyze_pairs([obs(532, a), obs(780, b, mask=mask)], {"test": p},
                            n_boot=0, expected=(1, 0))


class TestPairedWave(unittest.TestCase):
    def test_detector_assignment(self):
        z = signal(9, 11, 13, 24, 27)
        z[24] = .5
        z[40] = .1
        self.assertEqual(pw._centres(z).tolist(), [9, 13, 27, 40])
        # 最近优先会留下一个未配对。最大基数方案应选择两项。
        self.assertEqual(pw._match(np.array([6, 10]), np.array([10, 14])), {6: 10, 10: 14})
        self.assertEqual(pw._match(np.array([9, 13]), np.array([12])), {13: 12})
        self.assertEqual(pw._match(np.array([8]), np.array([13])), {})

    def test_support(self):
        mask = np.ones(625, bool)
        mask[12] = False
        # 两中心距离合格，但分属两个共同有效段。紧邻缺口的端点不算峰。
        b = signal(14, 30)
        b[12] = np.nan
        row = one(signal(10, 30), b, signal(11, 30), mask)["pairs"][0]
        self.assertEqual((row["n_segments"], row["n_common"], row["n_pred"]), (2, 1, 1))
        self.assertEqual(row["share_reason"], "fewer_than_two_common_peaks")
        self.assertIsNone(row["share_mae"])
        self.assertEqual(row["common_dice"], .5)
        row = one(signal(10), signal(14), signal(), mask)["pairs"][0]
        self.assertEqual(row["reason"], "no_match_within_segment_and_tolerance")
        self.assertEqual(row["common_dice"], 0.)
        self.assertIsNone(row["abs_shift_cm"])
        mask[:] = False
        row = one(signal(), signal(), signal(), mask)["pairs"][0]
        self.assertEqual(row["reason"], "no_common_support")
        self.assertIsNone(row["f1_532"])
        self.assertIsNone(row["rmse_532"])
        mask[:2] = True
        row = one(signal(), signal(), signal(), mask)["pairs"][0]
        self.assertEqual(row["reason"], "no_segment_of_three_bins")
        self.assertIsNone(row["f1_532"])
        row = one(signal(), signal(), signal())["pairs"][0]
        self.assertEqual(row["reason"], "no_peaks_either")
        self.assertIsNone(row["common_dice"])
        self.assertEqual(row["f1_532"], 1.)

    def test_prediction_states_and_errors(self):
        a = signal(10, 30, 50, 70, 90)
        b = signal(14, 34, 54, 74, 94)
        pred = signal(12, 30, 34, 47, 77)
        result = one(a, b, pred)
        states = ["same_pred", "different_pred", "only_532", "only_other", "neither"]
        self.assertEqual([p["state"] for p in result["peaks"]], states)
        row = result["pairs"][0]
        self.assertEqual(row["same_pred_recall"], .2)
        self.assertEqual(row["pred_mae_532"], .8)
        self.assertEqual(row["shift_cm"], 8.)
        self.assertEqual(row["f1_532"], .6)
        self.assertEqual(row["f1_delta"], 0.)
        self.assertEqual(row["observation_532"], "00test-532")

    def test_intensity_sensitivity(self):
        a = signal(10, 400)
        b = a * ((1e7/780-pw.AXIS)/(1e7/532-pw.AXIS))**4
        row = one(a, b, a)["pairs"][0]
        self.assertAlmostEqual(row["share_mae_fourth"], 0.)
        self.assertLess(row["share_mae_fourth_minus_raw"], 0.)
        self.assertAlmostEqual(row["pred_mae_delta"], row["height_mae"])
        self.assertAlmostEqual(row["height_diff"], -row["height_mae"])
        row = one(a-1, b, a)["pairs"][0]
        self.assertEqual(row["share_reason"], "nonpositive_height")
        self.assertIsNone(row["share_mae_fourth"])

    def test_species_and_bootstrap(self):
        rows, pred = [], {}
        for sid, species in (("a", "X"), ("b", "X"), ("c", "Y")):
            for w in (532, 780, 785) if sid == "a" else (532, 780):
                rows.append(obs(w, signal(12) if sid != "b" else signal(12, 22), sid, species))
            pred[sid] = signal(12) if sid == "a" else signal()
        out = pw.analyze_pairs(rows, pred, n_boot=200, expected=(3, 1))
        self.assertEqual(out, pw.analyze_pairs(rows[::-1], pred, n_boot=200, expected=None))
        self.assertEqual(out["audit"][0]["n_unique_paired"], 3)
        self.assertEqual(out["audit"][1]["n_triple"], 1)
        metrics = {(r["wave"], r["metric"]): r for r in out["macro"]}
        # X 有 1 TP / 1 个预测 / 3 个参考，Y 无 TP。
        f = metrics[780, "f1_532"]
        self.assertEqual((f["estimate"], f["lo95"], f["hi95"]), (.25, 0., .5))
        self.assertIsNone(metrics[785, "f1_532"]["lo95"])
        self.assertEqual(metrics[780, "f1_delta"]["hi95"], 0.)

    def test_rejects(self):
        a, b = obs("532", signal()), obs("780", signal())
        pred = {"test": signal()}
        with self.assertRaises(ValueError):
            pw.analyze_pairs([a, b], pred)
        for rows, preds in (([a, a, b], pred), ([a, b], {}), ([a, b], {"test": np.zeros((2, 625))}),
                            ([a, dict(b, species="other")], pred), ([a, dict(b, mask=2*signal(1))], pred),
                            ([a, dict(b, y=np.full(625, np.nan))], pred),
                            ([a, dict(b, observation_id=a["observation_id"])], pred)):
            with self.assertRaises(ValueError):
                pw.analyze_pairs(rows, preds, expected=None)


if __name__ == "__main__":
    unittest.main()
