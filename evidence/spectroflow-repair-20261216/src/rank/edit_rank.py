"""Single-parent edit reranking. Training targets stay outside inference."""
import torch
from torch import nn
from torch.nn import functional as F


def _ids(*columns):
    return torch.unique(torch.stack(columns, dim=1), dim=0,
                        return_inverse=True, return_counts=True)[1:]


@torch.no_grad()
def targets(species, condition, specimen, keep_tp, keep_fp, n_ref, gained, lost,
            edit_fp):
    """Use complete training panels: one row per specimen and condition.
    Input counts are integer tensors. gained/lost are sizes of set differences
    of matched REFERENCE identities. edit_fp is the final count, not its delta.
    """
    g, size = _ids(species, condition)
    if len(_ids(specimen, condition)[1]) != len(g):
        raise ValueError("Use one row per specimen/condition within one training panel")
    sp, _ = _ids(species)
    cells_per_species = torch.bincount(sp, weights=1.0 / size[g].float())
    weight = 1.0 / (size[g].float() * cells_per_species[sp])

    def pool(x):
        sums = torch.zeros_like(size, dtype=torch.float32)
        return sums.scatter_add_(0, g, x.float())[g, None]

    def f1(tp, fp, ref):
        den = tp + fp + ref
        return torch.where(den == 0, torch.ones_like(den), 2 * tp / den.clamp_min(1))

    t, p, n = map(pool, (keep_tp, keep_fp, n_ref))
    dt, dp = gained.float() - lost.float(), edit_fp.float() - keep_fp[:, None].float()
    delta = f1(t + dt, p + dp, n) - f1(t, p, n)
    success = (gained > 0) & (lost == 0) & (dp <= 0)
    return delta, success, weight


class EditHead(nn.Module):
    """Equivariant head over eligible edits. KEEP has no candidate slot."""
    def __init__(self, features, hidden=24):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features * 2, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2))

    def forward(self, x, legal):
        # x: [views, edits, features]. legal is prediction-side only.
        x = x.masked_fill(~legal[..., None], 0.)
        mean = x.sum(1, keepdim=True) / legal.sum(1)[:, None, None].clamp_min(1)
        return self.net(torch.cat([x, x - mean], dim=-1)).unbind(-1)


def edit_loss(rank, gate, legal, known, delta, success, weight):
    """Within each view prefer safe successes, then larger marginal F1.
    Independent binary loss estimates P(safe success | proposed edit).
    Entirely negative menus train the gate. KEEP and padding are excluded.
    """
    ok = legal & known
    rank = rank.float().masked_fill(~ok, 0.)
    gate = gate.float().masked_fill(~ok, 0.)
    better = success[:, :, None] & ~success[:, None, :]
    tie = success[:, :, None] == success[:, None, :]
    better |= tie & (delta[:, :, None] > delta[:, None, :] + 1e-7)
    pairs = better & ok[:, :, None] & ok[:, None, :]
    pair = F.softplus(rank[:, None, :] - rank[:, :, None])
    row_rank = pair.masked_fill(~pairs, 0.).sum((1, 2)) / pairs.sum((1, 2)).clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(gate, success.float(), reduction="none")
    row_gate = bce.masked_fill(~ok, 0.).sum(1) / ok.sum(1).clamp_min(1)
    w = weight.float() / weight.sum().clamp_min(1e-12)
    return (row_rank * w).sum(), (row_gate * w).sum()


@torch.no_grad()
def decide_edit(rank, gate, legal, cut):
    """Return zero-based candidate index or -1 for KEEP, plus selected p.
    gate is a raw logit, or an inner-calibrated logit. Rank first, gate second.
    """
    if not 0 <= cut <= 1:
        raise ValueError("cut must be a probability")
    if rank.size(1) == 0:
        return rank.new_full((len(rank),), -1, dtype=torch.long), rank.new_zeros(len(rank))
    if not torch.isfinite(rank[legal]).all() or not torch.isfinite(gate[legal]).all():
        raise ValueError("non-finite predictor on a legal edit")
    i = rank.masked_fill(~legal, -torch.inf).argmax(1)
    has = legal.any(1)
    p = gate.gather(1, i[:, None]).squeeze(1).float().sigmoid().masked_fill(~has, 0.)
    return i.masked_fill(~has | (p < cut), -1), p
