"""训练侧掩码、稀疏标签与有向转移的合成测试。"""
import unittest

import torch
from torch.testing import assert_close

if __package__:
    from .neural import DirectionalVOI, PhysASUNet
    from .supervision import event_means, expected_df1, first_stage_loss, voi_loss
    from .test_neural import synthetic
else:
    from neural import DirectionalVOI, PhysASUNet
    from supervision import event_means, expected_df1, first_stage_loss, voi_loss
    from test_neural import synthetic


class SupervisionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2027)

    def stage(self):
        net = PhysASUNet(ir_dim=4, context_dim=6, family_dim=17, alt_dim=5, render_dim=3)
        data = synthetic()
        out = net(**data)
        valid = data["family_valid"]
        rv = valid[..., None].repeat(1, 1, 3)
        rv[0, 0, 1:] = False
        render = net.score_renders(out.family_token, torch.randn(3, 3, 3, 3), rv)
        av = out.alt.valid
        safe = torch.zeros_like(valid).float().masked_fill(~valid, torch.nan)
        safe[0, 2] = 1.
        labels = dict(keep_risk=torch.zeros(3, 2), keep_known=torch.ones(3, 2, dtype=torch.bool),
                      alt_gained=av.float(), alt_lost=torch.zeros_like(av).float(),
                      alt_dfp=-av.float(), alt_known=av, family_safe=safe, family_known=valid,
                      reachable=safe.clone(), reach_known=valid, shift_target=torch.zeros_like(safe),
                      shift_known=safe == 1., render_safe=safe[..., None].expand_as(rv),
                      render_known=rv, weight=torch.tensor([1., 1., .5]))
        return net, out, render, labels

    def test_aggregation_and_gradients(self):
        net, out, scores, labels = self.stage()
        report = first_stage_loss(out, scores, **labels)
        assert_close(report.loss, report.add + report.alt + report.keep * .25)
        assert_close(report.terms["rank"], -out.family_logit[0].log_softmax(-1)[2])
        # 族内完全相同的渲染重复三次，不应放大该族权重。
        uniform = scores[:, :, :1].expand_as(scores)
        duplicated = first_stage_loss(out, uniform, **labels)
        labels["render_known"] = labels["render_known"][:, :, :1]
        labels["render_safe"] = labels["render_safe"][:, :, :1]
        single = first_stage_loss(out, uniform[:, :, :1], **labels)
        assert_close(single.terms["render"], duplicated.terms["render"])
        report.loss.backward()
        for name, p in net.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_all_negative_and_all_unobserved(self):
        net, out, scores, labels = self.stage()
        labels["family_safe"] = torch.zeros_like(labels["family_safe"])
        labels["shift_known"] = torch.zeros_like(labels["shift_known"])
        report = first_stage_loss(out, scores, **labels)
        self.assertEqual(report.terms["rank"].item(), 0.)
        self.assertGreater(report.terms["safe"].item(), 0.)
        for key, value in labels.items():
            if key.endswith("_known"):
                labels[key] = torch.zeros_like(value)
            elif key != "weight":
                labels[key] = torch.full_like(value, torch.nan)
        empty = first_stage_loss(out, scores, **labels)
        self.assertEqual(empty.loss.item(), 0.)
        empty.loss.backward()
        for name, p in net.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertEqual(p.grad.abs().sum().item(), 0., name)

    def test_six_directions_and_expected_value(self):
        net = DirectionalVOI(4)
        out = net(torch.randn(7, 4))
        tp = torch.tensor([0., 0., 1., 1., 2., 1., torch.nan])
        fp = torch.tensor([1., 0., 2., 1., 3., 0., torch.nan])
        gained = torch.tensor([1., 0., 0., 1., 0., 1., torch.nan])
        lost = torch.tensor([0., 0., 1., 0., 1., 1., torch.nan])
        report = voi_loss(out, tp=tp, fp=fp, gained=gained, lost=lost,
                          delta_fp=-fp, valid=torch.isfinite(tp))
        self.assertEqual(report.event.tolist(), [0, 1, 2, 3, 4, 5, -1])
        assert_close(report.loss, report.risk + report.transition + report.counts)
        report.loss.backward()
        for name, p in net.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        margins = torch.tensor([.2, .0, -.3, .1, -.1, .0, torch.nan])
        means = event_means(report.event, margins, torch.ones(7))
        assert_close(means, margins[:6].double())
        estimate = expected_df1(out, means)
        assert_close(estimate, (out.event_probability * margins[None, :6]).sum(1))
        self.assertTrue(torch.isfinite(out.priority(estimate)).all())

    def test_missing_class_fallback_and_impossible_counts(self):
        event = torch.tensor([0, 0, 3])
        means = event_means(event, torch.tensor([.1, .3, .0]), torch.tensor([1., 3., 1.]))
        assert_close(means, torch.tensor([.25, .2, .2, 0., .2, .2], dtype=torch.float64))
        with self.assertRaises(ValueError):
            event_means(event, torch.zeros(3), torch.zeros(3))
        out = DirectionalVOI(4)(torch.randn(3, 4))
        zeros = torch.zeros(3)
        with self.assertRaises(ValueError):
            voi_loss(out, tp=zeros, fp=zeros, gained=zeros, lost=torch.ones(3),
                     delta_fp=zeros, valid=torch.ones(3, dtype=torch.bool))
        missing = voi_loss(out, tp=zeros, fp=zeros, gained=zeros, lost=zeros,
                           delta_fp=zeros, valid=torch.zeros(3, dtype=torch.bool))
        self.assertEqual(missing.loss.item(), 0.)
        missing.loss.backward()


if __name__ == "__main__":
    unittest.main()
