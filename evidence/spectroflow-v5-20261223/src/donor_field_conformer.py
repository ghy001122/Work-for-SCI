"""SpectroField-Former network. IR support and train-pool donors only at prediction time."""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F
try:
    from .lg_rel_router import LGRelRouter, _span, _sum
except ImportError:
    from lg_rel_router import LGRelRouter, _span, _sum


def pos_features(x, d):
    # Wave numbers in cm^-1, periods from local structure to full spectral span.
    periods = torch.logspace(math.log10(8.), math.log10(8192.), (d+1)//2, device=x.device)
    a = x.float()[..., None] * (2.*math.pi/periods)
    return torch.cat([a.cos(), a.sin()], -1)[..., :d]


class DonorAdapter(nn.Module):
    """Donor Raman queries its own IR. The adapter sees only the Raman label
    and low-dimensional common-support difference. Missing evidence has a null key.
    """
    def __init__(self, dim=16, block=32):
        super().__init__()
        self.block, self.dim = block, dim
        self.q = nn.Linear(3, dim)
        self.k = nn.Linear(2, dim)
        self.g = nn.Sequential(nn.Linear(5, dim), nn.SiLU(), nn.Linear(dim, 3))
        self.register_buffer("bound", torch.tensor([1., .55, .45]))

    def forward(self, ir, mask, donor_ir, donor_mask, donor_raman, donor_weight):
        b, k, length = donor_ir.shape
        common = donor_mask.bool() & mask[:, None].bool()
        pad = (-length) % self.block
        def pool(z):
            return F.pad(z.masked_fill(~common, 0.), (0,pad)).reshape(b,k,-1,self.block).sum(-1)
        n = pool(common.float())
        def describe(z):
            v = pool(z.float()) / n.clamp_min(1)
            rms = (pool(z.float().square()) / n.clamp_min(1) + 1e-8).sqrt()
            return torch.stack([v,rms], -1)
        di = describe(donor_ir)
        diff = describe(ir[:, None].expand_as(donor_ir)) - di
        # The Raman support provides per-centre shape attributes. No query Raman enters.
        y = donor_raman.float().nan_to_num(0.)
        flat = y.reshape(-1, 1, 625)
        r = torch.stack([y, F.avg_pool1d(flat, 7, 1, 3).reshape_as(y),
                           F.max_pool1d(flat, 9, 1, 4).reshape_as(y)], -1)
        posq = pos_features(180 + 2*torch.arange(625, device=ir.device), self.dim)
        posk = pos_features(374 + 2*(self.block*torch.arange(di.size(2), device=ir.device)
                            + (self.block-1)/2.), self.dim)
        q = self.q(r) + posq
        key = self.k(di) + posk
        # Null position has zero difference and zero attention logit.
        score = (q @ key.transpose(-2,-1)) / math.sqrt(self.dim)
        score = score.masked_fill((n == 0).unsqueeze(-2), -torch.inf)
        attn = F.pad(score, (0,1)).softmax(-1)[..., :-1]
        delta = attn @ diff
        def adapt(d):
            return self.g(torch.cat([d,r], -1))
        change = self.bound * torch.tanh(adapt(delta) - adapt(torch.zeros_like(delta)))
        return (change * donor_weight[:, :, None, None]).sum(1)


class MultiKernel(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.conv = nn.ModuleList([nn.Conv1d(d, d, k, padding=k//2, groups=d) for k in (5,13,33)])
        self.proj = nn.Sequential(nn.Linear(3*d, d), nn.SiLU(), nn.Dropout(dropout))

    def forward(self, x):
        v = torch.cat([c(x.transpose(1,2)) for c in self.conv], 1)
        return self.proj(v.transpose(1,2))


def ff(d, drop):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d,d*2), nn.SiLU(), nn.Dropout(drop),
                         nn.Linear(d*2,d), nn.Dropout(drop))


class Conformer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ff1, self.ff2 = ff(d, dropout), ff(d, dropout)
        self.pre = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.conv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,2*d), nn.GLU(-1), MultiKernel(d,dropout))
        self.end = nn.LayerNorm(d)

    def forward(self, h):
        h = h + 0.5*self.ff1(h)
        z = self.pre(h)
        h = h + self.drop(self.attn(z,z,z,need_weights=False)[0])
        h = h + self.conv(h)
        return self.end(h + 0.5*self.ff2(h))


class FieldNet(nn.Module):
    def __init__(self, width=48, heads=4, layers=2, dropout=.15, context=True, feature_dim=42):
        super().__init__()
        self.router = LGRelRouter()
        self.adapter = DonorAdapter()
        self.inp = nn.Sequential(nn.Linear(feature_dim+11, width), nn.LayerNorm(width), nn.SiLU())
        self.register_buffer("pos", pos_features(180+2*torch.arange(625), width))
        self.context = context
        if context:
            self.stem = MultiKernel(width, dropout)
            self.blocks = nn.ModuleList([Conformer(width,heads,dropout) for _ in range(layers)])
        else:
            self.blocks = nn.ModuleList([ff(width,dropout) for _ in range(2*layers)])
        # Three residual event heads and a separate sharp centre head.
        self.residual = nn.Linear(width,3)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.attr = nn.Linear(width,4)
        self.count = nn.Linear(2*width,49)

    def forward(self, ir, mask, features, anchor_logit, donor_ir=None, donor_mask=None,
                donor_raman=None, donor_weight=None):
        b = ir.size(0)
        if tuple(ir.shape)!=(b,1814) or mask.shape!=ir.shape or features.shape[:2]!=(b,625) or anchor_logit.shape!=(b,625):
            raise ValueError("expected IR/mask [B,1814], features [B,625,F], anchor_logit [B,625]")
        if (donor_ir is None) != (donor_raman is None):
            raise ValueError("provide both donor_ir and donor_raman or neither")
        if donor_ir is None:
            if donor_mask is not None or donor_weight is not None:
                raise ValueError("donor_mask/weight require donor_ir")
            change = ir.new_zeros((b,625,3))
            entropy = None
        else:
            k = donor_ir.shape[1]
            if not k or donor_ir.shape!=(b,k,1814) or donor_raman.shape!=(b,k,625):
                raise ValueError("expected donor_ir [B,K,1814], donor_raman [B,K,625], K>=1")
            if donor_mask is None:
                donor_mask = torch.isfinite(donor_ir)
            if donor_weight is None:
                donor_weight = ir.new_ones((b,k))
            if donor_mask.shape!=donor_ir.shape or donor_weight.shape!=(b,k):
                raise ValueError("invalid donor support shape")
            w = donor_weight.float().clamp_min(0)
            w = w / w.sum(-1,keepdim=True).clamp_min(1e-10)
            entropy = -(w*w.clamp_min(1e-10).log()).sum(-1) / math.log(max(k,2))
            change = self.adapter(ir, mask, donor_ir, donor_mask, donor_raman, w)
        a = self.router(ir, mask, entropy)
        gate = a["route"]
        z = torch.cat([features, anchor_logit[...,None], a["visibility"],
                       a["reliability"][...,None], gate, change], -1)
        h = self.inp(z) + self.pos
        if self.context:
            h = h + self.stem(h)
        for layer in self.blocks:
            h = layer(h) if self.context else h + layer(h)
        raw = self.residual(h)
        corr = (gate * raw).sum(-1)
        center, area, width, bg = self.attr(h).unbind(-1)
        # Only the background is smoothed deterministically after the pointwise ablation.
        background = .30*F.avg_pool1d(torch.sigmoid(bg[:,None]-2.), 41,1,20,count_include_pad=False).squeeze(1)
        return dict(**a, logits=anchor_logit + corr, center_logits=center,
                    area=F.softplus(area)*4., width=2.+14.*torch.sigmoid(width-1.),
                    background=background, hidden=h, correction=corr, donor_delta=change,
                    count_logits=self.count(torch.cat([h.mean(1),h.amax(1)],-1)))


def field_loss(out, target, valid, *, centers, sample_weight=None, ir_clean=None,
               clean_mask=None, loss_weights=None, reliability_target=None, route_target=None, low_band_weight=1.):
    """First-stage supervision. Realized edit gains and rank loss are trained separately.
    centers is a binary impulse train detected within contiguous training target segments.
    """
    v = valid.bool()
    x = target.float().masked_fill(~v, 0.)
    pulse = centers.bool() & v
    i, start, end = _span(v)
    def around(r):
        return torch.maximum(i-r,start), torch.minimum(i+r,end)
    lo,hi = around(4)
    hits = (_sum(pulse.float(),lo,hi)>0).float()
    def mean(z, support):
        return z.masked_fill(~support,0).sum(-1)/support.sum(-1).clamp_min(1)
    def bce(q,p):
        return F.binary_cross_entropy_with_logits(q.float(),p.float(),reduction='none')
    if not 0 < low_band_weight <= 5:raise ValueError("low_band_weight")
    band = 1.+(low_band_weight-1.)*(i < 97).float()
    def band_mean(z,support):
        return (z*band).masked_fill(~support,0).sum(-1)/(support*band).sum(-1).clamp_min(1.)
    localize = bce(out["center_logits"],pulse)
    weights = dict(event=1.,localize=.20,count=.06,shape=.15,anchor=.012,blind=.05,reliability=.05,route=.05)
    if loss_weights:
        if set(loss_weights)-set(weights):
            raise ValueError("unknown field_loss weights")
        weights.update(loss_weights)
    # Surrogate attributes from a local linear baseline. Only fully supported,
    # isolated, positive training peaks contribute to width/area estimates.
    lo,hi = around(10)
    good = (pulse & (hi-lo==20) & (_sum(pulse.float(),lo,hi)==1))
    pedestal = .5*(x.gather(1, lo.clamp(0,624)) + x.gather(1,hi.clamp(0,624)))
    peak = (x - pedestal).clamp_min(0)
    a = 2.*(_sum(x,lo,hi)-21.*pedestal).clamp_min(0)
    w = (a/(2.535*peak.clamp_min(1e-4))).clamp(2,16)
    good = good & (peak>.02) & (a>.01)
    def huber(t,y):
        return F.smooth_l1_loss(t.float(), y, reduction='none')
    shape = mean(huber(out["area"].log1p(),a.log1p()) +
                 huber(out["width"].log(),w.log()),good)
    shape = shape + mean(huber(5*out["background"],5*x),v & ~hits.bool())
    terms = dict(event=band_mean(bce(out["logits"],hits),v),
                 localize=band_mean(localize*(1.+8.*pulse.float()),v),
                 count=F.cross_entropy(out["count_logits"].float(),
                     pulse.long().sum(1).clamp_max(48),reduction="none"),
                 shape=shape,anchor=mean(out["correction"].float().square(),v))
    if ir_clean is not None:
        if clean_mask is None:
            raise ValueError("supply clean_mask equal to clean AND observed support")
        visible = clean_mask.bool()
        terms["blind"] = mean(huber(out["blind"],ir_clean.float().masked_fill(~visible,0)), visible)
    # Targets here are training-only, e.g. generated perturbation energy or achieved
    # hard re-detection rewards. Negative values mark unknown/unsupported targets.
    if reliability_target is not None:
        r = reliability_target.float()
        terms["reliability"] = mean((out["reliability"].float()-r.clamp(0,1)).square(), r>=0)
    if route_target is not None:
        y = route_target.long()
        loss = F.cross_entropy(out["route_logits"].float().transpose(1,2),y.clamp_min(0),reduction="none")
        terms["route"] = band_mean(loss,(y>=0) & v)
    losses = sum(weights[k]*value for k,value in terms.items())
    sw = v.any(1).float()
    if sample_weight is not None:
        sw = sw*sample_weight.float().reshape_as(sw)
    return (losses*sw).sum()/sw.sum().clamp_min(1e-8)
