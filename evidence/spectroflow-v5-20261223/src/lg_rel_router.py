"""Local reliability from a single IR trace. No condition IDs or paired views."""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F


def _span(m):
    """Inclusive ends of each contiguous valid segment, or [i+1, i-1] at a gap."""
    i = torch.arange(m.size(-1), device=m.device).expand_as(m)
    lo = torch.where(m, -1, i).cummax(-1).values + 1
    hi = torch.where(m, m.size(-1), i).flip(-1).cummin(-1).values.flip(-1) - 1
    return i, lo, hi


def _sum(x, lo, hi):
    # Leading axis can include additional feature channels. Bounds are inclusive.
    length = x.shape[-1]
    p = F.pad(x.cumsum(-1), (1, 0))
    y = p.gather(-1, (hi + 1).clamp(0, length)) - p.gather(-1, lo.clamp(0, length))
    return y.masked_fill(hi < lo, 0)


def _valid_mean(x, valid, dim=-1):
    return x.masked_fill(~valid, 0).sum(dim) / valid.sum(dim).clamp_min(1)


def _longest_missing(mask):
    i = torch.arange(mask.shape[-1], device=mask.device).expand_as(mask)
    prev = torch.where(mask, i, -1).cummax(-1).values
    return (i - prev).amax(-1).float() / mask.shape[-1]


def local_evidence(ir, mask):
    """17 local features and 6 strictly blind predictors. All local windows stop at gaps."""
    with torch.autocast(device_type=ir.device.type, enabled=False):
        m = mask.bool()
        x = ir.float().masked_fill(~m, 0)
        i, start, end = _span(m)
        dist = torch.minimum(i - start, end - i).clamp_min(0)
        vals = [x, dist.float().clamp(max=64) / 64,
                (end - start + 1).clamp_min(0).float() / x.size(-1)]
        for r in (4, 16, 48):
            lo = torch.maximum(i - r, start)
            hi = torch.minimum(i + r, end)
            n = (hi - lo + 1).float().clamp_min(1)
            mean = _sum(x, lo, hi) / n
            var = (_sum(x.square(), lo, hi) / n - mean.square()).clamp_min(0)
            vals += [mean, (var + 1e-8).sqrt()]
        # All pairs and their statistics lie in the same visible segment as the centre.
        for lag in (1, 2, 4, 8):
            x2 = x.roll(-lag, dims=-1)
            lo = torch.maximum(i - 24, start)
            hi = torch.minimum(i + 24, end) - lag
            n = (hi - lo + 1).float().clamp_min(1)
            a, b = _sum(x, lo, hi) / n, _sum(x2, lo, hi) / n
            va = (_sum(x*x, lo, hi) / n - a*a).clamp_min(0)
            vb = (_sum(x2*x2, lo, hi) / n - b*b).clamp_min(0)
            cov = _sum(x*x2, lo, hi) / n - a*b
            corr = (cov / ((va + 1e-6) * (vb + 1e-6)).sqrt()).clamp(-1, 1)
            rms = (_sum((x-x2).square(), lo, hi)/n + 1e-9).sqrt()
            vals.extend([corr.masked_fill(n < 3, 0), rms.masked_fill(hi < lo, 0)])
        # Do not use whole-trace normalisation or centre-dependent weights in this head.
        blind = []
        for hole, radius in ((1, 6), (4, 16), (9, 40)):
            l = torch.maximum(i-radius, start)
            h = torch.minimum(i+radius, end)
            left = _sum(x, l, i-hole-1) / (i-hole-l).float().clamp_min(1)
            right = _sum(x, i+hole+1, h) / (h-i-hole).float().clamp_min(1)
            blind += [left, right]
        visible = m.unsqueeze(-1)
        return torch.stack(vals, -1)*visible, torch.stack(blind, -1)*visible


class LGRelRouter(nn.Module):
    """Return a Raman-grid reliability estimate and a three-way local gate."""
    def __init__(self, hidden=24):
        super().__init__()
        self.blind = nn.Sequential(nn.Linear(6, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.local = nn.Sequential(nn.Linear(19, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.fuse = nn.Sequential(nn.Linear(2*hidden+10, hidden), nn.SiLU(), nn.Linear(hidden, 4))
        self.register_buffer("coincident", torch.arange(625) - 97, persistent=False)

    def forward(self, ir, mask, entropy=None):
        m = mask.bool()
        feat, blind = local_evidence(ir, m)
        recon = self.blind(blind).squeeze(-1)
        err = (ir.float().masked_fill(~m, 0) - recon).abs()
        h = self.local(torch.cat([feat, recon[..., None], err[..., None]], -1))
        h = h * m[..., None]
        global_ir = h.sum(1) / m.sum(1, keepdim=True).clamp_min(1)
        obs = self.coincident >= 0
        j = self.coincident.clamp_min(0)
        available = m[:, j] & obs
        vis = torch.stack([(~obs).expand_as(available), obs & ~available, available], -1).float()
        local = h[:, j, :] * available.unsqueeze(-1)
        if entropy is None:
            entropy = ir.new_zeros((ir.shape[0],))
        gaps = []
        for part in torch.tensor_split(m, 3, dim=1):
            gaps += [1-part.float().mean(-1), _longest_missing(part)]
        summary = torch.cat([global_ir, torch.stack(gaps + [entropy.reshape(-1)], -1)], -1)
        q = self.fuse(torch.cat([local, summary[:, None, :].expand(-1, 625, -1), vis], -1))
        return dict(visibility=vis, reliability=torch.sigmoid(q[..., 0]),
                    route_logits=q[..., 1:], route=F.softmax(q[..., 1:], -1), blind=recon)


@torch.no_grad()
def augment_ir(ir, mask, snr_db=15., sigma=0., gap=0., *, generator=None):
    """One augmentation per supplied batch. Noise RMS relative to centred observed signal.
    Supply a generator on the same device for deterministic draws. No clipping/rescaling.
    """
    if not 0 <= gap < 1 or sigma < 0:
        raise ValueError("expected 0 <= gap < 1 and sigma >= 0")
    m = mask.bool().clone()
    x = ir.float().masked_fill(~m, 0)
    if gap:
        w = max(1, int(round(x.shape[-1]*gap)))
        start = torch.randint(0, x.shape[-1]-w+1, (x.shape[0], 1), generator=generator, device=x.device)
        j = torch.arange(x.shape[-1], device=x.device)
        m &= (j < start) | (j >= start+w)
    if snr_db is not None:
        # Synthesise a noise process independently of intensity. Never convolve the input across gaps.
        z = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        if sigma:
            r = int(math.ceil(4*sigma))
            v = torch.arange(-r, r+1, device=x.device)
            k = torch.softmax(-0.5*(v/sigma).square(), dim=0)
            z = F.conv1d(z[:, None], k[None, None], padding=r).squeeze(1)
        def centre(u):
            return (u - _valid_mean(u, m)[:, None]).masked_fill(~m, 0)
        z = centre(z)
        scale = (centre(x).norm(dim=1) / z.norm(dim=1).clamp_min(1e-8)) * (10.0**(-snr_db/20.))
        x = x + z*scale[:, None]
    return x.masked_fill(~m, 0), m
