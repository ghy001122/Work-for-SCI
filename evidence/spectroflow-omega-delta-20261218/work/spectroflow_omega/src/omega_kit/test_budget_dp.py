"""Run python -B test_budget_dp.py -v. Optionally add --slots PATH/slots.csv
to cross-check the archived d814c5b K,T,A,B,C diagnostic, never to fit a head.
"""
import csv
import sys
import unittest
from collections import defaultdict

import numpy as np
import torch

if __package__:
    from . import exact_f1_reference as ref
    from .budget_dp import CONDITIONS, SEEDS, Panel, dual_step, hard_select
else:
    import exact_f1_reference as ref
    from budget_dp import CONDITIONS, SEEDS, Panel, dual_step, hard_select


def sample(seed=2026):
    rng = np.random.default_rng(seed)
    roster = {j: s for j, s in enumerate("ABBCCCDDDD")}
    keys = [(j, c) for c in CONDITIONS for j in roster]
    rng.shuffle(keys)
    specimen, condition = map(list, zip(*keys))
    species = [roster[j] for j in specimen]
    n = np.array([0 if s == "B" else j % 5 + 1 for j, s in zip(specimen, species)])
    valid = rng.random((len(keys), 5)) > .35
    valid[:, 0] = True
    valid[0, 1:] = False
    tp = rng.integers(n[:, None] + 1, size=valid.shape)
    fp = rng.integers(4, size=valid.shape)
    lost = np.maximum(0, tp[:, :1] - tp)
    logits = rng.normal(size=valid.shape)
    logits[:, 0] = 0.
    logits[~valid] = np.nan
    kwargs = dict(roster=roster, specimen=specimen, species=species, condition=condition,
                  n_ref=n, tp=np.where(valid, tp, np.nan), fp=np.where(valid, fp, -1),
                  lost=np.where(valid, lost, -1), valid=valid)
    return kwargs, logits


def compare_reference(data, logits, tau=.83, exhaustive=True):
    """Independent per-cell NumPy convolution and conditional logit gradient."""
    panel = Panel(**data)
    x = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
    dual = (.07, .11, .09)
    report = panel.objective(x, dual, temperature=tau, costs=(0.,) * 4)
    report.loss.backward()
    cell = np.empty((5, len(panel.species_order)))
    grad = np.zeros_like(logits)
    rates = np.zeros(3)
    groups = defaultdict(list)
    for i, (s, c) in enumerate(zip(data["species"], data["condition"])):
        groups[c, s].append(i)
    ns, nn = len(panel.species_order), len(data["roster"])
    for ic, c in enumerate(CONDITIONS):
        for js, s in enumerate(panel.species_order):
            ids = groups[c, s]
            n = data["n_ref"][ids].sum()
            rows = []
            for i in ids:
                ok = data["valid"][i]
                rows.append((logits[i, ok] / tau, data["tp"][i, ok], data["fp"][i, ok]))
            cell[ic, js], cost = ref.score(rows, n)
            if exhaustive:
                np.testing.assert_allclose(ref.brute(rows, n), [cell[ic, js], cost], atol=2e-12)
            if ic == 0:
                weight = .30 / ns
                coeff = np.array([1 / (ns * len(ids)), 0., 0.])
            else:
                weight = .175 / ns
                coeff = np.array([0., 1 / (4 * ns * len(ids)), 1 / (4 * nn)])
            rates += cost * coeff
            derivatives = ref.logit_gradient(rows, n, fp_penalty=(coeff @ dual) / weight)
            for i, g in zip(ids, derivatives):
                grad[i, data["valid"][i]] = -weight * g / tau
    for actual, expected in ((report.cell_f1, cell), (report.rates, rates),
                             (report.condition_f1, cell.mean(1)), (x.grad, grad)):
        np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-11, atol=2e-13)
    np.testing.assert_allclose(report.degraded_fp.detach().item(), rates[2] * 4 * nn)
    assert (x.grad[~panel.valid] == 0).all()
    return float(np.max(abs(report.cell_f1.detach().numpy() - cell))), float(np.max(abs(x.grad.numpy() - grad)))


def check_frozen_csv(path):
    """Use historical scores as numerical inputs only. Exclude the double ADD."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        records = [r for r in csv.DictReader(f) if r["slot"] != "AB"]
    keys = sorted({int(r["v"]) for r in records})
    assert keys == list(range(800))
    by_view = {int(r["v"]): r for r in records if r["slot"] == "K"}
    specimen, species, condition = ([by_view[i][k] for i in keys]
                                    for k in ("specimen", "species", "condition"))
    roster = dict(zip(specimen, species))
    assert len(roster) == 160 and len(set(species)) == 88
    valid = np.zeros((800, 5), dtype=bool)
    tp, fp, lost, x = [np.full((800, 5), np.nan) for _ in range(4)]
    for r in records:
        i, j = int(r["v"]), ("K", "T", "A", "B", "C").index(r["slot"])
        assert not valid[i, j]
        valid[i, j] = True
        tp[i, j], fp[i, j], lost[i, j] = map(int, (r["tp"], r["fp"], r["l"]))
        x[i, j] = 0. if j == 0 else float(r["logit"])
    data = dict(species=species, specimen=specimen, condition=condition, roster=roster,
                n_ref=np.array([int(by_view[i]["ref"]) for i in keys]), tp=tp, fp=fp,
                lost=lost, valid=valid)
    baseline = Panel(**data).hard_score(torch.zeros(800, dtype=torch.long))
    np.testing.assert_allclose([float(baseline.clean_f1), float(baseline.degraded_f1)],
                               [.225694, .164440], rtol=0., atol=5e-7)
    np.testing.assert_allclose(baseline.rates.numpy(), [1.151894, .927746, 530 / 640],
                               rtol=0., atol=5e-7)
    assert baseline.degraded_fp.item() == 530
    print("d814c5b K, clean/degraded F1, FP rates, degraded TP/FP",
          baseline.clean_f1.item(), baseline.degraded_f1.item(), baseline.rates.tolist(),
          baseline.degraded_tp.item(), baseline.degraded_fp.item())
    print("440 cells, max F1/gradient absolute errors vs NumPy",
          compare_reference(data, x, tau=1., exhaustive=False))


class TestBudgetDP(unittest.TestCase):
    def test_pooled_macro_gradient(self):
        for seed in SEEDS:
            compare_reference(*sample(seed))

    def test_empty_reference(self):
        data, _ = sample()
        data["tp"][:] = data["fp"][:] = data["lost"][:] = 0
        data["n_ref"][:] = 0
        data["valid"][:] = True
        x = torch.zeros((50, 5), dtype=torch.float64)
        out = Panel(**data).objective(x, [0.] * 3)
        torch.testing.assert_close(out.cell_f1, torch.ones_like(out.cell_f1))
        data["fp"][:, 1:] = 1
        out = Panel(**data).objective(x, [0.] * 3)
        np.testing.assert_allclose(out.cell_f1[0].numpy(), .2 ** np.arange(1, 5))

    def test_identity_loss_new_empty_and_misleading(self):
        # K hits a reference. T trades its identity at unchanged TP.
        data, _ = sample()
        data["n_ref"][:] = 2
        data["valid"][:] = True
        data["tp"][:] = [1, 1, 0, 0, 1]
        data["fp"][:] = [0, 0, 0, 2, 1]
        data["lost"][:] = [0, 1, 1, 1, 0]
        p = Panel(**data)
        for j, expected in enumerate([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0],
                                      [1, 0, 1, 2], [0, 0, 0, 1]]):
            result = p.hard_score(torch.full((50,), j))
            np.testing.assert_allclose(result.penalty.numpy(), expected)
        x = torch.zeros(50, 5, dtype=torch.float64, requires_grad=True)
        out = p.objective(x, [0.] * 3)
        np.testing.assert_allclose(out.penalty.detach().numpy(), [.6, .2, .2, .6])
        out.loss.backward()
        h = 1e-5
        step = torch.zeros_like(x)
        step[0, 2] = h
        f = lambda a: p.objective(a, [0.] * 3).loss.item()
        self.assertAlmostEqual(x.grad[0, 2].item(), (f(x + step) - f(x - step)) / (2*h), places=9)

    def test_roster_counts_and_mask(self):
        for problem in ("dropped", "repeated", "foreign", "missing_k", "ref",
                        "lost_k", "nan", "fraction", "unrealizable"):
            data, _ = sample()
            if problem == "dropped":
                data["roster"].pop(0)
            elif problem == "repeated":
                for key in ("species", "specimen", "condition"):
                    data[key][1] = data[key][0]
            elif problem == "foreign":
                data["species"][0] = "outside"
            elif problem == "missing_k":
                data["valid"][0, 0] = False
            elif problem == "ref":
                data["n_ref"][0] += 1
            elif problem == "lost_k":
                data["lost"][0, 0] = 1
            elif problem == "nan":
                data["tp"][0, 0] = np.nan
            elif problem == "fraction":
                data["tp"][0, 0] = .5
            else:
                data["tp"][0, 0] = 42
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                Panel(**data)
        data, logits = sample()
        p = Panel(**data)
        with self.assertRaises(ValueError):
            p.hard_score(torch.ones(50, dtype=torch.long))
        with self.assertRaises(ValueError):
            p.objective(torch.tensor(logits[:-1]), [0.] * 3)
        with self.assertRaises(ValueError):
            p.objective(torch.tensor(logits), [0., 0., -1.])

    def test_projected_ascent_and_floor(self):
        gap = torch.tensor([.2, -.1, -.6], dtype=torch.float64, requires_grad=True)
        updated = dual_step([0., .3, .1], gap, lr=.5)
        self.assertFalse(updated.requires_grad)
        np.testing.assert_allclose(updated.numpy(), [.1, .25, 0.])
        data, _ = sample()
        data["fp"][:] = 2
        p = Panel(**data)
        np.testing.assert_allclose(p.minimum_rates().numpy(), [2., 2., 2.])
        out = p.hard_score(torch.zeros(50, dtype=torch.long))
        self.assertEqual(out.degraded_fp.item(), 80.)
        np.testing.assert_allclose(out.gap.numpy(), [2-1.171, 2-.96, 2-550/640])

    def test_full_panel_arbiter_step(self):
        if __package__:
            from .neural import FiveSlotArbiter
        else:
            from neural import FiveSlotArbiter
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            data, _ = sample()
            panel = Panel(**data)
            model = FiveSlotArbiter(context_dim=3, alt_dim=4, add_dim=6)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            context, alt, add = torch.randn(50, 3), torch.randn(50, 4), torch.randn(50, 3, 6)
            alt[~panel.valid[:, 1]] = torch.nan
            add[~panel.valid[:, 2:]] = torch.nan
            logits = model(context, alt, add, panel.valid).logits
            report = panel.objective(logits, torch.zeros(3))
            report.loss.backward()
            for branch in (model.alt, model.add):
                grads = [w.grad for w in branch.parameters()]
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.)
            optimizer.step()
            updated = dual_step(torch.zeros(3), report.gap)
            self.assertTrue(torch.isfinite(updated).all())
            new = model(context, alt, add, panel.valid).logits
            self.assertFalse(torch.equal(logits, new))

    def test_ensemble_only_unique_strict_winner(self):
        # Mean logits, not votes. Invalid entries can be arbitrarily large.
        one = torch.tensor([[0., 1., -1., -2., 99.], [0., 1., 1., -1., 99.],
                            [0., 0., -1., -1., 99.], [0., 1., 2., 3., 99.]])
        valid = torch.ones_like(one, dtype=torch.bool)
        valid[:, 4] = False
        ensemble = {s: one.clone() for s in SEEDS}
        ensemble[2028][0, 1] = -5.
        self.assertEqual(hard_select(ensemble, valid).tolist(), [0, 0, 0, 3])
        with self.assertRaises(ValueError):
            hard_select({2026: one}, valid)
        ensemble[2028][0, 1] = torch.nan
        with self.assertRaises(ValueError):
            hard_select(ensemble, valid)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if "--slots" in sys.argv:
        i = sys.argv.index("--slots")
        check_frozen_csv(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    unittest.main()
