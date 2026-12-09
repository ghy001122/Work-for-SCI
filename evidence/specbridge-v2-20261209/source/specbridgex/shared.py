"""Shared measured/theory components of SpecBridge-X. Requires PyTorch.

DualIREncoder()(x[Q,1814], observed[Q,1814]) -> IRTokens([Q,40,32], [Q,40], [40]).
x is already scaled on visible intensities. Fill values under observed=False are ignored.
ShiftKernelHead.peak_features(query, reference, peak_cm[P,J], peak_valid[P,J]) -> [P,J,32].
ShiftKernelHead()(features[P,J,32], peak_valid[P,J], mode) -> kernel[P,J,9], shift_cm[P,J].
make_transfer() -> ModuleDict with keys encoder/shift_head. The forward mode is not state.
active_donor_support(a[N,H,K], null[N,H], top_m=None) -> ActiveSupport.
"""
import math
from typing import NamedTuple, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class IRTokens(NamedTuple):
    tokens: Tensor
    valid: Tensor
    centers_cm: Tensor


class ActiveSupport(NamedTuple):
    pair_index: Tensor
    weights: Tensor
    null_weight: Tensor
    dropped_mass: Tensor


def _position(cm: Tensor) -> Tensor:
    # Periods vary from local oscillations to broad changes across the physical axis.
    freq = torch.exp(torch.arange(0, 32, 2, device=cm.device, dtype=torch.float32)
                     * (-math.log(10000.) / 32.))
    phase = cm.float().unsqueeze(-1) * freq
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


def _sg_channels(x: Tensor, valid: Tensor) -> Tensor:
    """Five channels. Quadratic, nine observed neighbours, including one-sided edges."""
    q, size = x.shape
    clean = torch.where(valid, x.float(), torch.zeros_like(x, dtype=torch.float32))
    index = torch.arange(size, device=x.device).expand(q, -1)
    # Boundaries of the continuous observed run containing each index.
    start = torch.where(valid, -torch.ones_like(index), index).cummax(1).values + 1
    end = torch.where(valid, torch.full_like(index, size), index).flip([1]).cummin(1).values.flip([1]) - 1
    sg_valid = valid & (end - start + 1 >= 9)
    center = torch.minimum(torch.maximum(index, start + 4), end - 4).clamp(0, size - 1)
    window = F.pad(clean, (4, 4)).unfold(1, 9, 1)
    t = torch.arange(-4, 5, device=x.device, dtype=torch.float32)
    quadratic = t.square() - t.square().mean()
    slope = (window * (t / t.square().sum())).sum(-1).gather(1, center)
    curvature = (window * (quadratic / quadratic.square().sum())).sum(-1).gather(1, center)
    # derivative of the fitted polynomial at the query index, per cm^-1 (grid step=2).
    derivative = (slope + 2. * (index - center).float() * curvature) / 2.
    derivative = torch.where(sg_valid, derivative, torch.zeros_like(derivative))
    boundary = valid & ((index == start) | (index == end))
    return torch.stack((clean, derivative, valid.float(), sg_valid.float(), boundary.float()), dim=1)


class DualIREncoder(nn.Module):
    """Wave-number aware encoder; all trainable parameters are shared by query and reference."""
    def __init__(self):
        super().__init__()
        axis = torch.arange(374., 4001., 2.)
        # Left-closed bins; include 4000 in the last token.
        edges = torch.cat([torch.linspace(374., 1428., 25)[:-1],
                           torch.linspace(1428., 1600., 5)[:-1],
                           torch.linspace(1600., 4000., 13)])
        bin_ids = torch.bucketize(axis, edges[1:-1], right=True)
        self.register_buffer("axis", axis)
        self.register_buffer("bin_ids", bin_ids)
        self.register_buffer("centers_cm", (edges[:-1] + edges[1:]) / 2.)
        self.scales = nn.ModuleList([nn.Conv1d(5, 12, k, padding=k // 2) for k in (3, 9, 17)])
        self.fusion = nn.Conv1d(36, 32, 1)
        self.residuals = nn.ModuleList([nn.Conv1d(32, 32, 3, padding=1) for _ in range(2)])
        self.ln_attn = nn.LayerNorm(32)
        self.attn = nn.MultiheadAttention(32, 4, dropout=0., batch_first=True)
        self.ln_ffn = nn.LayerNorm(32)
        self.ffn = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, x: Tensor, observed: Tensor, derivative_observed: Optional[Tensor] = None) -> IRTokens:
        if x.ndim != 2 or x.shape != observed.shape or x.size(1) != self.axis.numel():
            raise ValueError("Expected scaled IR and observation mask [Q,1814] on the 374:2:4000 axis")
        valid = observed.bool()
        channels = _sg_channels(x, valid)
        if derivative_observed is not None:
            joint = _sg_channels(x, valid & derivative_observed.bool())
            channels = torch.stack((channels[:,0],joint[:,1],channels[:,2],joint[:,3],channels[:,4]),dim=1)
        local = self.fusion(torch.cat([F.gelu(conv(channels)) for conv in self.scales], dim=1))
        local = local * valid[:, None, :]
        for conv in self.residuals:
            local = (local + F.gelu(conv(local))) * valid[:, None, :]

        # We accumulate in fp32 even when convolution or attention uses autocast.
        features = local.float().transpose(1, 2)
        sums = features.new_zeros(x.size(0), 40, 32).index_add(1, self.bin_ids, features)
        counts = features.new_zeros(x.size(0), 40).index_add(1, self.bin_ids, valid.float())
        token_valid = counts > 0
        tokens = sums / counts.clamp_min(1.)[:, :, None] + _position(self.centers_cm)[None]
        rows = torch.nonzero(token_valid.any(dim=1), as_tuple=False).flatten()
        out = torch.zeros_like(tokens)
        if rows.numel():
            active = tokens.index_select(0, rows)
            keys = token_valid.index_select(0, rows)
            norm = self.ln_attn(active)
            mixed = active + self.attn(norm, norm, norm, key_padding_mask=~keys, need_weights=False)[0]
            mixed = mixed + self.ffn(self.ln_ffn(mixed))
            out = out.index_copy(0, rows, mixed.masked_fill(~keys[:, :, None], 0.).to(out.dtype))
        return IRTokens(out, token_valid, self.centers_cm)


class ShiftKernelHead(nn.Module):
    """Same 32-d conditional map and 9-bin transport law in lanes A and B."""
    def __init__(self):
        super().__init__()
        self.shared_z = nn.Parameter(torch.zeros(()))
        self.readout = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.register_buffer("offsets", torch.arange(-8., 9., 2.))

    def peak_features(self, query: IRTokens, reference: IRTokens,
                      peak_cm: Tensor, peak_valid: Tensor,
                      frozen_weights: Optional[Tensor] = None, return_weights: bool = False):
        """Coordinate-conditioned readout of the two shared encoder outputs."""
        if query.tokens.shape != reference.tokens.shape or peak_valid.shape != peak_cm.shape:
            raise ValueError("Aligned query/reference token arrays and matching peak tables required")
        if peak_cm.ndim != 2 or peak_cm.size(0) != query.tokens.size(0):
            raise ValueError("Expected one peak row per query-reference pair")
        common = query.valid & reference.valid
        coord = _position(torch.where(peak_valid.bool(), peak_cm, torch.zeros_like(peak_cm)))
        keys = 0.5 * (query.tokens + reference.tokens)
        logits = torch.einsum("pjd,ptd->pjt", coord.to(keys.dtype), keys).float() / math.sqrt(32.)
        # A finite sentinel avoids NaN on rows with no common token.
        if frozen_weights is None:
            weight = F.softmax(logits.masked_fill(~common[:, None], torch.finfo(logits.dtype).min), dim=-1)
            weight = weight * common[:, None]
        else:
            if frozen_weights.shape != logits.shape:
                raise ValueError("Wrong frozen peak-to-token attention topology")
            weight = frozen_weights
        delta = query.tokens - reference.tokens
        diff = torch.einsum("pjt,ptd->pjd", weight.to(delta.dtype), delta)
        diff = diff.masked_fill(~peak_valid.bool()[:, :, None], 0.)
        return (diff,weight) if return_weights else diff

    def forward(self, features: Tensor, peak_valid: Tensor, mode: str = "conditional"):
        if features.shape[:-1] != peak_valid.shape or features.shape[-1] != 32:
            raise ValueError("Expected [P,J,32] features and a matching [P,J] peak mask")
        if mode == "shared":
            z = self.shared_z.expand_as(peak_valid)
        elif mode == "conditional":
            clean = features.masked_fill(~peak_valid.bool().unsqueeze(-1), 0.)
            z = self.shared_z + self.readout(clean).squeeze(-1)
        else:
            raise ValueError("shift mode must be shared or conditional")
        shift = (8. * z.float().tanh()).masked_fill(~peak_valid.bool(), 0.)
        position = (shift + 8.) / 2.
        left = position.detach().floor().long().clamp(0, 8)
        right = (left + 1).clamp_max(8)
        frac = position - left.float()
        kernel = ((1. - frac[..., None]) * F.one_hot(left, 9)
                  + frac[..., None] * F.one_hot(right, 9))
        return kernel, (kernel * self.offsets).sum(-1)


def make_transfer() -> nn.ModuleDict:
    return nn.ModuleDict({"encoder": DualIREncoder(), "shift_head": ShiftKernelHead()})


def active_donor_support(a: Tensor, null: Tensor, top_m: Optional[int] = None) -> ActiveSupport:
    """Post-entmax FP32 indices; a and null retain gradients. Columns follow stable donor ID order."""
    if a.ndim != 3 or null.shape != a.shape[:2] or not a.is_floating_point():
        raise ValueError("Expected floating donor weights [N,H,K] and null masses [N,H]")
    if a.dtype != torch.float32:
        raise ValueError("Call support selection on the fp32 entmax weights before any downcast")
    if top_m is not None and (not isinstance(top_m, int) or top_m < 1):
        raise ValueError("Use None for exact support or a strictly positive integer")
    keep = (a > 0).any(dim=1)
    if top_m is None or top_m >= a.size(2):
        return ActiveSupport(keep.nonzero(as_tuple=False), a, null, torch.zeros_like(null))
    rank = torch.argsort(a.sum(dim=1), dim=-1, descending=True, stable=True)
    chosen = torch.zeros_like(keep).scatter_(1, rank[:, :top_m], True) & keep
    lost = a.masked_fill(chosen[:, None], 0.).sum(-1)
    weights = a.masked_fill(~chosen[:, None], 0.)
    return ActiveSupport(chosen.nonzero(as_tuple=False), weights, null + lost, lost)
