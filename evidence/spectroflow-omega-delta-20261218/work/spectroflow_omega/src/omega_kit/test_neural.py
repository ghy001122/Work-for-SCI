"""合成张量接口测试。在 kit 目录运行 python -m unittest -v test_neural。"""

import unittest

import torch
from torch.testing import assert_close

if __package__:
    from .neural import AltOutput, DirectionalVOI, FiveSlotArbiter, PhysASUNet, QualityModulator
else:
    from neural import AltOutput, DirectionalVOI, FiveSlotArbiter, PhysASUNet, QualityModulator


def synthetic():
    """第 0 行部分缺测，第 1 行 IR 全缺，第 2 行没有 ADD/ALT。"""
    ir_valid = torch.tensor([[1, 0, 1, 0], [0, 0, 0, 0], [0, 1, 1, 1]], dtype=torch.bool)
    fam = torch.tensor([[1, 1, 1], [1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    alt = torch.tensor([[1, 1], [0, 1], [0, 0]], dtype=torch.bool)
    local = torch.zeros_like(fam)
    local[0, 1] = True
    known = torch.zeros(3, 3, 3, dtype=torch.bool)
    known[0, 0, 1:] = True
    unknown = torch.zeros_like(known)
    unknown[0, 2, 0] = True
    weights = torch.full((3, 3, 3), torch.nan)
    weights[0, 0, 1:] = torch.tensor([.7, -.8])
    bounds = torch.tensor([-8., 8.]).expand(3, 3, 2).clone()
    bounds[0, 0, 0] = -1.
    bounds[0, 1, 1] = 0.
    bounds[0, 2] = 0.
    bounds[~fam] = torch.nan

    def padded(mask, width):
        return torch.randn(*mask.shape, width).masked_fill(~mask[..., None], torch.nan)

    return dict(ir=padded(ir_valid, 4), ir_valid=ir_valid, context=torch.randn(3, 6),
                family=padded(fam, 17), family_valid=fam, local_ir=padded(local, 9),
                local_valid=local, edge_weight=weights, edge_known=known,
                edge_unknown=unknown, shift_bounds=bounds, alt=padded(alt, 5),
                alt_valid=alt, is_t1=torch.tensor([[0, 1], [0, 1], [0, 0]], dtype=torch.bool))


class NeuralTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)

    @staticmethod
    def stage():
        return PhysASUNet(ir_dim=4, context_dim=6, family_dim=17, alt_dim=5, render_dim=3)

    def test_reachable_shift_render_and_gradient(self):
        net, inputs = self.stage(), synthetic()
        out = net(**inputs)
        valid = inputs["family_valid"]
        self.assertEqual(out.family_token.shape, (3, 3, 32))
        self.assertEqual(out.keep_risk_logits.shape, (3, 2))
        lo, hi = inputs["shift_bounds"][valid].unbind(-1)
        self.assertTrue((out.shift_cm[valid] >= lo).all() and (out.shift_cm[valid] <= hi).all())
        self.assertTrue((out.shift_cm[~valid] == 0.).all())
        self.assertTrue(torch.isneginf(out.alt.utility()[~out.alt.valid]).all())
        render_valid = valid[..., None].repeat(1, 1, 2)
        render_valid[0, 0, 1] = False
        variants = torch.randn(3, 3, 2, 3).masked_fill(~render_valid[..., None], torch.nan)
        scores = net.score_renders(out.family_token, variants, render_valid)
        self.assertEqual(scores.shape, render_valid.shape)
        self.assertTrue((scores[~render_valid] == 0.).all())
        loss = sum(x.square().mean() for x in (
            out.keep_risk_logits, out.family_logit, out.reachable_logit, out.shift_cm,
            scores, out.alt.loss_logit, out.alt.utility()[out.alt.valid]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(net.cross.in_proj_weight.grad.abs().sum().item(), 0.)
        self.assertGreater(net.shift[-1].weight.grad.abs().sum().item(), 0.)

    def test_branch_isolation_and_missing_data(self):
        net, inputs = self.stage(), synthetic()
        a = net(**inputs)
        b = net(**{k: v.nan_to_num(nan=1.e6) if v.is_floating_point() else v
                   for k, v in inputs.items()})
        assert_close(a, b)
        changed_t = net(**dict(inputs, alt=inputs["alt"] + 3., is_t1=~inputs["is_t1"]))
        assert_close(a.family_logit, changed_t.family_logit)
        assert_close(a.keep_risk_logits, changed_t.keep_risk_logits)
        self.assertFalse(torch.equal(a.alt.gained, changed_t.alt.gained))
        changed_graph = net(**dict(inputs, edge_weight=-inputs["edge_weight"]))
        assert_close(a.alt, changed_graph.alt)
        assert_close(a.keep_risk_logits, changed_graph.keep_risk_logits)
        self.assertFalse(torch.equal(a.family_token[0, 0], changed_graph.family_token[0, 0]))
        assert_close(a.family_token[0, 1:], changed_graph.family_token[0, 1:])
        with self.assertRaises(ValueError):
            net(**dict(inputs, local_ir=torch.full_like(inputs["local_ir"], torch.nan)))
        with self.assertRaises(ValueError):
            net(**dict(inputs, shift_bounds=-inputs["shift_bounds"]))

    def test_zero_length_inputs(self):
        net, inputs = self.stage(), synthetic()
        for key, tensor in inputs.items():
            if key.startswith("edge_"):
                inputs[key] = tensor[:, :0, :0]
            elif key != "context":
                inputs[key] = tensor[:, :0]
        out = net(**inputs)
        self.assertEqual(out.family_logit.shape, (3, 0))
        self.assertEqual(out.alt.utility().shape, (3, 0))
        self.assertTrue(torch.isfinite(out.keep_risk_logits).all())

    def test_alt_savings_and_losses(self):
        gained = torch.tensor([[1., 1., 0.]])
        lost = torch.tensor([[0., 1., 0.]])
        delta_fp = torch.tensor([[0., -1., -1.]])
        alt = AltOutput(torch.zeros_like(gained), gained, lost, delta_fp, torch.ones_like(gained, dtype=torch.bool))
        assert_close(alt.utility(), torch.tensor([[1., -.15, .35]]))

    def test_five_slots_and_keep_ties(self):
        head = FiveSlotArbiter(6, 4, 5)
        mask = torch.tensor([[1, 1, 1, 0, 1], [1, 0, 0, 0, 0]], dtype=torch.bool)
        c = torch.randn(2, 6, requires_grad=True)
        t = torch.randn(2, 4).masked_fill(~mask[:, 1:2], torch.nan).requires_grad_()
        a = torch.randn(2, 3, 5).masked_fill(~mask[:, 2:, None], torch.nan).requires_grad_()
        out = head(c, t, a, mask)
        assert_close(out.probabilities.sum(-1), torch.ones(2))
        self.assertTrue((out.logits[:, 0] == 0.).all())
        self.assertTrue((out.probabilities[~mask] == 0.).all())
        self.assertTrue(torch.isneginf(out.logits[~mask]).all())
        self.assertEqual(out.probabilities[1, 0].item(), 1.)
        permuted = head(c, t, a.flip(1), mask[:, [0, 1, 4, 3, 2]])
        assert_close(permuted.logits, out.logits[:, [0, 1, 4, 3, 2]])
        out.probabilities[:, 0].sum().backward()
        self.assertTrue(all(p.grad is None for p in (c, t, a)))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters()))
        for p in head.parameters():
            torch.nn.init.zeros_(p)
        self.assertTrue((head(c, t, a, mask).logits.argmax(-1) == 0).all())
        mask[:, 0] = False
        with self.assertRaises(ValueError):
            head(c, t, a, mask)

    def test_quality_initial_identity_and_bounds(self):
        mod = QualityModulator(8)
        quality = torch.randn(3, 8)
        ab = torch.tensor([[0., 1.], [.42, .6], [.1, .9]])
        revised = mod(quality, ab)
        assert_close(revised, ab, rtol=0., atol=0.)
        revised.sum().backward()
        self.assertTrue((mod.delta[-1].bias.grad > 0).all())
        with torch.no_grad():
            mod.delta[-1].bias.copy_(torch.tensor([100., -100.]))
        updated = mod(quality, ab)
        self.assertTrue(((updated >= 0.) & (updated <= 1.)).all())
        self.assertTrue(updated[1, 0] > ab[1, 0] and updated[1, 1] < ab[1, 1])
        assert_close(updated[0], ab[0])

    def test_voi_joint_event_probabilities_and_priority(self):
        net = DirectionalVOI(12)
        out = net(torch.randn(8, 12))
        events, risk = out.event_probability, out.risk
        self.assertEqual(events.shape, (8, 6))
        assert_close(events.sum(-1), torch.ones(8))
        assert_close(events[:, :2].sum(-1), risk[:, 0])
        self.assertTrue((risk[:, 1] <= risk[:, 0]).all())
        self.assertTrue((out.gained >= events[:, 0] + events[:, 3]).all())
        self.assertTrue((out.lost >= events[:, 2] + events[:, 4]).all())
        base = torch.randn(8)
        priority = out.priority(base)
        assert_close(priority, base + .05 * (events[:, 0] - events[:, 2]) +
                     .02 * (out.gained - out.lost - out.delta_fp))
        with self.assertRaises(ValueError):
            out.priority(base[:, None])
        priority.mean().backward()
        for name, p in net.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertTrue(net.current.weight.grad.abs().sum() > 0.)
        self.assertTrue(net.transition.weight.grad.abs().sum() > 0.)


if __name__ == "__main__":
    unittest.main()
