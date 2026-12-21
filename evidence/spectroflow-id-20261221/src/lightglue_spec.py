"""SpectroFlow-ID+ first-stage proposal model.

Adaptations of LightGlue (ICCV 2023), R2Former (CVPR 2023), and D-FINE
(ICLR 2025). No image weights. Match *Raman proposals* across sources, never
require an IR band at the Raman position. This file ranks a full pool. The
actual release and the single-step shift remain discrete physical operations.

API
---
model = LightGlueSpec(width=32, heads=4)
pred = model(**x)
loss, metrics = proposal_loss(pred, y)
o = ensemble_predict([m2026, m2027, m2028], **x)

x holds only inference tensors. B batches are independent views. Pad each
axis to at least one entry and pass Boolean masks. Use one token per distinct
physical render; identical line aliases are merged. Alternate widths of one
family compete for one release position downstream.
  ir, observed         [B,1814] scaled IR, valid mask, 374:2:4000
  families, valid      [B,F,6], [B,F]. Stored columns are Raman center and
                       FWHM in cm^-1, relative height, prominence, anchor flag
                       (1=S, 0=single ADD), fixed physical score.
  sources, source_mask [B,E,P,4], [B,E,P]. Same first four columns. Each E
                       is an independent training-side donor group or expert.
  graph                [B,F,F,2] shrunk log odds, common observed species count.

Supervision y is separate. No true Raman support, species, gallery, condition,
historical target IDs or downstream scores enter forward(). Never use a
training label to build or filter the candidate list. For each outer training
role rebuild donor features in subfolds; the next-stage arbiter receives only
out-of-species predictions. These functions operate on role-local batches
and do not themselves partition the study. Keep geometry and predicted
quantities in a canonical order across seeds. Never average hidden coordinates
of independently trained networks directly.
"""
from __future__ import annotations
import numpy as np

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = nn = F = None

RAMAN = np.arange(180., 1430., 2.)
BINS = np.arange(-16., 17., 2.)


def tri_graph(votes, centers, groups=None, shrink=10.):
    """Unpadded panel [observations,F] -> [F,F,2]. Incidence: +1, -1, 0.

    Use only the eligible training bank. For Omega's [F,S] signed panel
    select eligible columns and transpose. Do not pass normalized rates.
    """
    v, mu = np.asarray(votes), np.asarray(centers, float)
    if (mu.ndim != 1 or v.ndim != 2 or v.shape[1] != len(mu)
            or not np.isin(v, [-1, 0, 1]).all()
            or not np.all((mu >= 180) & (mu <= 1428))
            or not np.isfinite(shrink) or shrink < 0):
        raise ValueError("invalid physical panel")
    if groups is not None:
        g = np.asarray(groups)
        if g.shape != (len(v),):
            raise ValueError("one donor key per observation")
        rows = []
        for key in np.unique(g):
            w = v[g == key]
            rows.append(np.where((w > 0).any(0), 1, np.where((w < 0).any(0), -1, 0)))
        v = np.array(rows).reshape(-1, len(mu))
    p, n = (v > 0).astype(float), (v < 0).astype(float)
    pp, nn0, pn = p.T @ p, n.T @ n, p.T @ n
    count = pp + nn0 + pn + pn.T
    eligible = np.abs(mu[:, None] - mu[None]) > 16
    odds = np.log((pp+.5)*(nn0+.5) / ((pn+.5)*(pn.T+.5)))
    weight = np.divide(count * odds, count+shrink, out=np.zeros_like(odds), where=count > 0)
    return np.stack([weight * eligible, count * eligible], -1).astype(np.float32)


def pack_sources(records):
    """Group (origin, line_id, center, width, height, prominence) by origin.

    Identity keys here are *training-side source provenance*, never a target
    reference ID. E.g., use one origin per donor species, not one per view.
    Repeated aliases for an origin and a physical line must have identical
    attributes. Do not collapse genuinely different neighboring modes.
    """
    blocks = {}
    for origin, key, *fields in records:
        a = np.asarray(fields, dtype=np.float32)
        if (a.shape != (4,) or not np.isfinite(a).all() or not 180 <= a[0] <= 1428
                or a[1] <= 0 or min(a[2:]) < 0):
            raise ValueError("invalid source line")
        b = blocks.setdefault(origin, {})
        if key in b and not np.array_equal(b[key], a):
            raise ValueError("inconsistent source aliases")
        b[key] = a
    x = np.zeros((max(len(blocks), 1), max(map(len, blocks.values()), default=1), 4),
                 dtype=np.float32)
    mask = np.zeros(x.shape[:2], bool)
    for j, b in enumerate(blocks.values()):
        x[j, :len(b)] = list(b.values())
        mask[j, :len(b)] = True
    return x, mask


def partial_match_np(affinity, source_gate, family_gate, allowed):
    """Numerical reference for a single [P,F] *source*, empty rows allowed."""
    a, ok = np.asarray(affinity, float), np.asarray(allowed, bool)
    p, f = np.asarray(source_gate, float), np.asarray(family_gate, float)
    if (a.ndim != 2 or ok.shape != a.shape or (len(p), len(f)) != a.shape
            or not np.isfinite(a[ok]).all() or not np.all((p >= 0) & (p <= 1))
            or not np.all((f >= 0) & (f <= 1))):
        raise ValueError("bad matching operands")
    def softmax(axis):
        x = np.where(ok, a, -np.inf)
        maximum = x.max(axis, keepdims=True)
        e = np.exp(x-np.where(np.isfinite(maximum), maximum, 0.))
        return e / np.maximum(e.sum(axis, keepdims=True), 1.)
    return softmax(0)*softmax(1)*p[:, None]*f[None]


def gallery_margin(spectra, gallery, gallery_mask, gallery_ids, gallery_species,
                   query_id, query_species):
    """TRAINING LABEL ONLY. K then candidate spectra, one gallery exemplar/species.

    Caller builds a role-legal pseudo-gallery disjoint from fitting donors.
    A single-specimen species may lack a positive, in which case return NaN.
    """
    y, g, m = np.asarray(spectra, float), np.asarray(gallery, float), np.asarray(gallery_mask, bool)
    ids, sp = np.asarray(gallery_ids), np.asarray(gallery_species)
    if (y.ndim != 2 or g.ndim != 2 or y.shape[1] != g.shape[1] or g.shape != m.shape
            or ids.shape != (len(g),) or sp.shape != ids.shape or (ids == query_id).any()
            or len(np.unique(ids)) != len(g) or len(np.unique(sp)) != len(g)):
        raise ValueError("invalid gallery or illegal self retrieval")
    common = m.all(0)
    pos = sp == query_species
    if not (common.any() and pos.any() and (~pos).any()):
        return np.full(len(y), np.nan)
    y, g = y[:, common], g[:, common]
    norm = np.linalg.norm(g, axis=1)
    if not np.isfinite(g).all() or (norm == 0).any():
        raise ValueError("invalid gallery support")
    qn = np.linalg.norm(y, axis=1)
    sim = (y / np.maximum(qn[:, None], 1.e-12)) @ (g / norm[:, None]).T
    return np.where(qn > 0, sim[:, pos].max(1)-sim[:, ~pos].max(1), np.nan)


def profile_cost(families, isolated, parent, reference, support):
    """TRAINING ONLY. Shape residuals [F,17] for unique, isolated ADD labels.

    Use isolated=True only after matching a unique eligible residual on
    continuous reference support. The positive excess over frozen S is
    compared to a nonnegative compact pseudo-Voigt line of donor FWHM.
    Normalize local shapes to unit area. This does not tie IR to Raman area.
    Each residual bin contributes its *own* cost via a clipped +/-8 line;
    no loss on a fictitious average line between opposite modes. Unknown
    or boundary-truncated support is skipped. No test targets are required.
    """
    a, ok = np.asarray(families, float), np.asarray(isolated, bool)
    s, y, m = np.asarray(parent, float), np.asarray(reference, float), np.asarray(support, bool)
    if (a.shape != (len(ok), 6) or any(v.shape != (625,) for v in (s, y, m))
            or not np.isfinite(s).all() or not np.isfinite(y[m]).all()):
        raise ValueError("bad peak-line supervision")
    out = np.full((len(a), 17), np.nan)
    for j in np.flatnonzero(ok):
        mu, width = a[j, :2]
        if a[j, 4] != 0 or not 180 <= mu <= 1428 or not np.isfinite(width) or width <= 0:
            raise ValueError("only valid ADD proposals can receive profile supervision")
        radius = 8. + 3.*width
        if mu-radius < RAMAN[0] or mu+radius > RAMAN[-1]:
            continue
        w = np.abs(RAMAN-mu) <= radius
        if not m[w].all():
            continue
        residual = np.maximum(y[w]-s[w], 0.)
        if residual.sum() <= 1.e-8:
            continue
        u = np.abs(RAMAN[None, w] - mu - BINS.clip(-8, 8)[:, None])/width
        kernel = (.6*np.exp(-4*np.log(2.)*u**2)+.4/(1+4*u**2)) * (
            .5+.5*np.cos(np.pi*(u-2.).clip(0., 1.)))
        if np.any(kernel.sum(1) < 1.e-8):
            continue
        shape = kernel/kernel.sum(1, keepdims=True)
        # Squared Hellinger distance between normalized nonnegative profiles.
        out[j] = np.clip(1.-np.sqrt(shape) @ np.sqrt(residual/residual.sum()), 0., 1.)
    return out


def _needs_torch():
    if torch is None:
        raise ImportError("Neural training requires PyTorch. NumPy diagnostics remain available.")


def _masked_softmax(a, ok, dim):
    # Explicit zero rows and columns prevent all-mask NaNs.
    x = a.float().masked_fill(~ok, -torch.inf)
    x = torch.where(ok.any(dim=dim, keepdim=True), x, torch.zeros_like(x))
    return torch.softmax(x, dim).masked_fill(~ok, 0.).to(a.dtype)


def _line_features(x):
    return torch.stack(((x[..., 0]-804.)/624., torch.log1p(x[..., 1])/4.,
                        x[..., 2], x[..., 3]), -1)


class SegmentIR(nn.Module if nn else object):
    """Convolution and local differences require full uninterrupted support."""
    def __init__(self, width):
        _needs_torch()
        super().__init__()
        self.width = width
        self.convs = nn.ModuleList([nn.Conv1d(4, 8, k, padding=k//2) for k in (3, 7, 15)])
        self.proj = nn.Linear(4+3*8, width)
        self.patch_info = nn.Linear(2, width)
        self.empty = nn.Parameter(torch.zeros(1, 1, width))

    def forward(self, ir, observed):
        x = torch.where(observed, ir, 0.)
        d1 = ((x[:, 1:] - x[:, :-1])/2.) * (observed[:, 1:] & observed[:, :-1])
        support = observed[:, :-2] & observed[:, 1:-1] & observed[:, 2:]
        d2 = ((x[:, 2:]-2*x[:, 1:-1]+x[:, :-2])/4.) * support
        d1, d2 = F.pad(d1, (1, 0)), F.pad(d2, (1, 1))
        z = torch.stack((x, d1, d1.abs(), d2), 1)
        parts = [z]
        for k, conv in zip((3, 7, 15), self.convs):
            continuous = F.avg_pool1d(observed[:, None].float(), k, 1, k//2) == 1
            parts.append(F.gelu(conv(z)) * continuous)
        point = self.proj(torch.cat(parts, 1).transpose(1, 2)) * observed[..., None]
        b, size = ir.shape
        n, pad = (size+31)//32, (-size) % 32
        cnt = F.pad(observed, (0, pad)).view(b, n, 32).sum(2)
        patch = F.pad(point, (0, 0, 0, pad)).reshape(b, n, 32, self.width).sum(2)
        patch = patch / cnt.clamp_min(1).unsqueeze(-1)
        pos = torch.linspace(-1., 1., n, device=ir.device, dtype=ir.dtype).expand(b, -1)
        patch = patch + self.patch_info(torch.stack((pos, cnt.to(ir.dtype)/32.), -1))
        # A null token keeps global attention defined even for fully missing IR.
        patches = torch.cat((patch, self.empty.expand(b, -1, -1)), 1)
        pmask = F.pad(cnt > 0, (0, 1), value=True)
        return point, patches, pmask


class LightGlueSpec(nn.Module if nn else object):
    """Dense cross-source matching followed by contextual wide-pool reranking."""
    def __init__(self, width=32, heads=4, dropout=.05):
        _needs_torch()
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.enc = SegmentIR(width)
        self.family = nn.Linear(6, width)
        self.source = nn.Linear(4, width)
        self.ir_attention = nn.MultiheadAttention(width, heads, dropout, batch_first=True)
        self.local = nn.Linear(width+1, width)
        self.norm = nn.LayerNorm(width)
        self.key, self.query = nn.Linear(width, width), nn.Linear(width, width)
        self.sm, self.fm = nn.Linear(width, 1), nn.Linear(width, 1)
        self.fuse = nn.Sequential(nn.Linear(4*width+4, width), nn.GELU(), nn.LayerNorm(width))
        self.coarse_head = nn.Linear(width, 1)
        self.competition = nn.MultiheadAttention(width, heads, dropout, batch_first=True)
        self.refine = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                    nn.GELU(), nn.Dropout(dropout), nn.Linear(2*width, width))
        self.null_rival = nn.Parameter(torch.zeros(1, 1, width))
        self.summary = nn.Linear(width, 3)
        self.head = nn.Linear(width, 5)  # keep, recover, rank delta, margin, projected gain
        self.shift = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                   nn.Linear(width, 18))

        # Zero residual starts as an exact tie; the normal rank order remains
        # the fallback when no query supplies a trainable reserve contrast.
        self.reserve_vector = nn.Parameter(torch.zeros(width))

    def forward(self, *, ir, observed, families, valid, sources, source_mask, graph):
        b, nf, _ = families.shape
        if (ir.shape != (b,1814) or observed.shape != ir.shape or families.shape[-1] != 6
                or valid.shape != (b,nf) or sources.ndim != 4 or sources.shape[-1] != 4
                or sources.shape[0] != b or source_mask.shape != sources.shape[:-1]
                or min(nf, *sources.shape[1:3]) < 1 or graph.shape != (b,nf,nf,2)
                or any(t.dtype != torch.bool for t in (valid, observed, source_mask))):
            raise ValueError("check batch shapes and Boolean masks")
        fam = families.masked_fill(~valid[...,None], 0.)
        src = sources.masked_fill(~source_mask[...,None], 0.)
        mu = fam[..., 0]
        pair = valid[:,:,None] & valid[:,None,:] & ((mu[:,:,None]-mu[:,None,:]).abs() > 16.)
        graph = graph.masked_fill(~pair[...,None], 0.)
        if (not all(torch.isfinite(z).all() for z in (ir[observed],fam,src,graph))
                or (graph[...,1] < 0).any() or ((fam[...,4] != 0) & (fam[...,4] != 1)).any()):
            raise ValueError("nonfinite observed value, invalid graph or bad anchor")
        for z, v in ((fam, valid), (src, source_mask)):
            if (v & ((z[...,0] < 180) | (z[...,0] > 1428) | (z[...,1] <= 0)
                     | (z[...,2] < 0) | (z[...,3] < 0))).any():
                raise ValueError("bad line geometry")
        anchor = valid & (fam[..., 4] > .5)
        addon = valid & ~anchor
        points, patches, pm = self.enc(ir, observed)
        ix = ((mu-374.)/2.).round().long()
        window = ix[...,None] + torch.arange(-4, 5, device=ir.device)
        local_known = valid & (window.min(-1).values >= 0) & (window.max(-1).values < 1814)
        local_known &= observed.gather(1, window.clamp(0,1813).flatten(1)).view(b,nf,9).all(2)
        local = points.gather(1, ix.clamp(0,1813)[...,None].expand(-1,-1,points.shape[-1]))
        local = self.local(torch.cat((local, local_known[...,None].to(local.dtype)), -1))
        f = self.family(torch.cat((_line_features(fam),fam[...,4:]), -1))
        context = self.ir_attention(f,patches,patches,key_padding_mask=~pm,need_weights=False)[0]
        f = self.norm(f + context + local*local_known[...,None])
        e = self.source(_line_features(src))
        delta = (src[...,0,None]-mu[:,None,None,:]).abs()
        ok = source_mask[...,None] & valid[:,None,None,:] & (delta <= 16.)
        affinity = torch.einsum("bepd,bfd->bepf",self.query(e),self.key(f))/f.shape[-1]**.5
        affinity = affinity - .5*(delta/8.).square()
        # A source or family can remain unmatched through its learned gate.
        mat = (_masked_softmax(affinity,ok,-1)*_masked_softmax(affinity,ok,-2)
               * torch.sigmoid(self.sm(e))*torch.sigmoid(self.fm(f)).squeeze(-1)[:,None,None])
        votes = mat.sum(2)                           # one unit at most per source
        mass = votes.sum(1)
        src_ctx = torch.einsum("bepf,bepd->bfd",mat,e)/mass.clamp_min(1.)[...,None]
        n_active = source_mask.any(2).sum(1,keepdim=True).clamp_min(1)
        w, count = graph.unbind(-1)
        w = torch.where(count>0,w,0.)
        def message(edge):
            return (edge @ f)/edge.sum(-1,keepdim=True).clamp_min(1.)
        aux = torch.stack((mass/n_active, votes.amax(1),
                           (pair & (count == 0)).sum(2)/pair.sum(2).clamp_min(1),
                           (torch.log1p(count)*pair).sum(2)/pair.sum(2).clamp_min(1)), -1)
        h = self.fuse(torch.cat((f,src_ctx,message(F.relu(w)),message(F.relu(-w)),aux),-1))
        coarse = self.coarse_head(h).squeeze(-1)
        # Soft coarse weighting. All proposals remain available to refinement.
        tokens = h * (0.5 + torch.sigmoid(coarse))[...,None]
        rivals = torch.cat((tokens,self.null_rival.expand(b,-1,-1)),1)
        c = self.competition(h,rivals,rivals,key_padding_mask=~F.pad(valid,(0,1),value=True),
                             need_weights=False)[0]
        h = h+c
        h = (h+self.refine(h))*valid[...,None]
        keep,safe,delta_score,margin,adv = self.head(h).unbind(-1)
        state = self.summary((h*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1))
        shift = self.shift(h)
        return _public(dict(keep_logit=keep, recovery_logit=safe, coarse=coarse,
                            rank=coarse+delta_score, margin=2.*margin.tanh(), gain=adv,
                            reserve_score=1.25*torch.tanh(h@self.reserve_vector)*addon,
                            embedding=h, shift_logits=shift, state_logits=state, matching=mat,
                            anchor=anchor, addon=addon, local_known=local_known))


def _public(out):
    a, m = out['anchor'], out['addon']
    for k in ('coarse','rank'):
        out[k] = out[k].masked_fill(~m, -1.e4)
    out['keep_probability'] = out['keep_logit'].sigmoid() * a
    out['recovery_probability'] = out['recovery_logit'].sigmoid() * m
    out['state_probs'] = out['state_logits'].softmax(-1)
    if 'shift_probs' not in out:
        out['shift_probs'] = out['shift_logits'].softmax(-1)
    return out


def ensemble_predict(models, **x):
    """Fixed three fitted seeds, one shared batch. Shift probabilities averaged.

    Each seed has its own hidden basis. Only compare and average values in
    shared output coordinates. Downstream models should consume these values,
    not hidden embeddings from separately trained subfolds.
    """
    _needs_torch()
    if len(models) != 3 or len(set(map(id, models))) != 3:
        raise ValueError("three independently fitted models required")
    with torch.no_grad():
        outs = [model.eval()(**x) for model in models]
        keys = ('keep_logit','recovery_logit','rank','coarse','margin','gain','reserve_score',
                'shift_logits','state_logits','matching','shift_probs')
        z = {k:torch.stack([o[k] for o in outs]).mean(0) for k in keys}
        z.update({k:outs[0][k] for k in ('anchor','addon','local_known')})
        z['rank_sd'] = torch.stack([o['rank'] for o in outs]).std(0,unbiased=False)
        z['reserve_sd'] = torch.stack([o['reserve_score'] for o in outs]).std(0,unbiased=False)
        # Query-wide offsets between seed scores have no ranking meaning.
        raw=torch.stack([o['reserve_score'] for o in outs])
        mask=z['addon'].to(raw.dtype)
        centered=raw-(raw*mask).sum(-1,keepdim=True)/mask.sum(-1,keepdim=True).clamp_min(1.)
        z['relative_reserve_sd']=centered.std(0,unbiased=False)*mask
        return _public(z)


def _average(v, w):
    return (v*w).sum()/w.sum().clamp_min(1.e-12)


def _label(y, key, template):
    val = torch.as_tensor(y[key], dtype=template.dtype, device=template.device).detach()
    if val.shape != template.shape or torch.isinf(val).any():
        raise ValueError("bad shape or infinite label: "+key)
    return val


def _first(s, u, known):
    """Per-view top regret. Append no ADD with fixed score and utility zero."""
    score = F.pad(s.masked_fill(~known, -torch.inf), (0, 1))
    utility = F.pad(u.nan_to_num().masked_fill(~known, 0.), (0, 1))
    peak = torch.max(utility, -1, keepdim=True).values
    return ((score+(peak-utility)).amax(-1) -
            score.masked_fill(utility != peak, -torch.inf).amax(-1))


def _reserve_loss(out, contexts, view_weight, shift_options):
    """Recompute which candidates can take slot three for this training seed.

    Re-rendering, the fixed first two choices, and their shift decisions are
    detached. The reserve head learns a counterfactual effect on the actual
    third-slot choice set, not a second, query-level absolute similarity.
    """
    pred=out['reserve_score'].float()
    if len(contexts)!=len(pred):
        raise ValueError('one reserve context or None per view')
    if all(ctx is None for ctx in contexts):
        return pred.sum()*0.
    scores = out['rank'].detach().cpu().numpy()
    probs = out['shift_probs'].detach().cpu().numpy()
    label = np.full(tuple(pred.shape),np.nan)
    for b,ctx in enumerate(contexts):
        if ctx is None:
            continue
        if ctx.n>pred.shape[1]:
            raise ValueError('reserve context exceeds actual candidate count')
        label[b,:ctx.n]=ctx.labels(scores[b,:ctx.n],probs[b,:ctx.n],shift_options)
    q=pred.new_tensor(label)
    ok=q.isfinite() & out['addon']
    # All-zero/all-tied lists teach no preference. Prior rank resolves ties.
    target=q.nan_to_num()
    peak=target.masked_fill(~ok,-4.).amax(1,keepdim=True)
    floor=target.masked_fill(~ok,4.).amin(1,keepdim=True)
    useful=(ok.sum(1)>=2) & ((peak-floor)[:,0]>1.e-7)
    # A list has one vote. Center both components so the common difficulty
    # of a query cannot dominate. No maximum over noisy gallery negatives.
    weight=ok.to(pred.dtype)/ok.sum(1,keepdim=True).clamp_min(1.)
    residual=pred-target
    residual=residual-(residual*weight).sum(1,keepdim=True)
    cost=.5*(weight*residual.square()).sum(1)
    return _average(cost,view_weight*useful)


def proposal_loss(out, y, weights=None, *, reserve_shift_options=None):
    """First-stage multitask objective, sparse labels allowed (unknown = NaN).

    y fields [B,F]: keep, safe (binary), utility (ADD over K), margin
    (gallery_margin), identity_weight (down-weight aliases of one true peak).
    [B]: base_margin (K), state (0 empty, 1 false only, 2 hit), view_weight
    (species balance, normalize repeated views). 'line_cost' [B,F,17]
    uses profile_cost. 'shift_targets' is a row-major B*F list of
    dfine_shift.Target. Assignment supervision 'correspondence' [B,E,P,F]
    is optional. Train ONLY rerendered labels from the actual hypothesis;
    keep template and independently generated shifted labels distinct.
    """
    _needs_torch()
    default = dict(keep=1.,safe=1.,first=.5,coarse_first=.25,gain=.25,
                   margin=.25,retrieval=.25,reserve=0.,state=.25,shift=.25,
                   profile=.10,correspondence=.10)
    if weights:
        if not set(weights).issubset(default):
            raise ValueError("unknown proposal loss")
        default.update(weights)
    if any(not np.isfinite(v) or v < 0 for v in default.values()):
        raise ValueError("invalid training weights")
    a, m = out['anchor'], out['addon']
    ref = out['rank'].float()
    vw, iw = torch.ones_like(ref[:,0]), torch.ones_like(ref)
    if 'view_weight' in y:
        vw = _label(y,'view_weight',vw)
    if 'identity_weight' in y:
        iw = _label(y,'identity_weight',iw)
    if not ((vw >= 0).all() and (iw >= 0).all()):
        raise ValueError("negative or missing weight")
    def relative(mask):
        z = iw*mask
        return vw[:,None]*z/z.sum(1,keepdim=True).clamp_min(1.e-12)
    obj = {}
    for field, logits, allowed in [('keep','keep_logit',a),('safe','recovery_logit',m)]:
        if field in y:
            label = _label(y,field,ref)
            mask = allowed & label.isfinite()
            if not ((label[mask] >= 0) & (label[mask] <= 1)).all():
                raise ValueError(field+" is outside [0,1]")
            bce = F.binary_cross_entropy_with_logits(out[logits].float(),
                    label.masked_fill(~mask,0.),reduction='none')
            obj[field] = _average(bce,relative(mask))
    if 'utility' in y:
        u = _label(y,'utility',ref)
        known = u.isfinite() & m & (iw > 0)
        w = vw*known.any(1)
        for k, key in [('rank','first'),('coarse','coarse_first')]:
            obj[key] = _average(_first(out[k].float(),u,known),w)
        obj['gain'] = _average(F.smooth_l1_loss(out['gain'].float(),u.nan_to_num(),
                                              reduction='none'),relative(known))
    if 'margin' in y:
        metric = _label(y,'margin',ref)
        known = (a | m) & metric.isfinite()
        obj['margin'] = _average(F.smooth_l1_loss(out['margin'].float(),metric.nan_to_num(),
                                                 reduction='none'),relative(known))
        # Production uses the role-local gallery & recomputed legal set.
        # The second branch is solely the standalone pre-filtered margin
        # contrast API. batch_targets always includes reserve_context.
        if default['reserve']>0 and 'reserve_context' in y:
            obj['reserve']=_reserve_loss(out,y['reserve_context'],vw,reserve_shift_options)
        elif default['reserve']>0:
            keep=known & m
            usable=keep.sum(1)>=2
            target=metric.nan_to_num().masked_fill(~keep,-8.)
            pred=out['margin'].float().masked_fill(~keep,-16.)
            peak=target.amax(-1,keepdim=True)
            reg=(pred+(peak-target)).masked_fill(~keep,-16.).amax(1)
            best=pred.masked_fill(target!=peak,-16.).amax(1)
            obj['reserve']=_average(reg-best,vw*usable)
        if 'base_margin' in y:
            base = _label(y,'base_margin',vw)[:,None]
            # Surrogate for losing/capturing top-1; exact ties evaluated by the frozen scorer.
            good = known & m & base.isfinite() & (base != 0) & (metric != 0)
            reward = (metric>0).float()-(base>0).float()
            obj['retrieval'] = _average(_first(ref,reward,good),vw*good.any(1))
    if 'state' in y:
        t = _label(y,'state',vw)
        val = t.isfinite()
        if not ((t[val] >= 0) & (t[val] <= 2) & (t[val].floor() == t[val])).all():
            raise ValueError("invalid K event")
        obj['state'] = _average(F.cross_entropy(out['state_logits'].float(),
                            t.nan_to_num().long(),reduction='none'),val*vw)
    if 'correspondence' in y:
        p = out['matching'].float()
        lab = _label(y,'correspondence',p)
        known = lab.isfinite()
        if ((lab[known] < 0)|(lab[known] > 1)).any() or ((p == 0)&(lab > 0)).any():
            raise ValueError("incompatible correspondence labels")
        nll = F.binary_cross_entropy(p.clamp(1.e-7,1.-1.e-7),lab.nan_to_num(),reduction='none')
        total = known.sum((1,2,3))
        obj['correspondence'] = _average((nll*known).sum((1,2,3))/total.clamp_min(1),
                                        vw*(total>0))
    if 'shift_targets' in y:
        if __package__:
            from .dfine_shift import torch_shift_loss
        else:
            from dfine_shift import torch_shift_loss
        labels = y['shift_targets']
        if len(labels) != m.numel():
            raise ValueError("need a flat B*F list of shift labels")
        supported = torch.tensor([t.mode != 'unknown' for t in labels],
                                 device=m.device).view_as(m)
        obj['shift'] = torch_shift_loss(out['shift_logits'].float().reshape(-1,18),
                    labels, relative(m & supported).detach().cpu().numpy().ravel())
    if 'line_cost' in y:
        pred = out['shift_logits'][...,:17].float()
        costs = _label(y,'line_cost',pred)
        # Conditional on target presence. Supervision gradients pass through
        # the location posterior. Null mass cannot buy a lower profile loss.
        val = costs.isfinite().all(-1) & m
        obj['profile'] = _average((pred.softmax(-1)*costs.nan_to_num()).sum(-1),relative(val))
    if not obj:
        raise ValueError("no recognized proposal supervision")
    return sum(loss*default[k] for k,loss in obj.items()), obj


def train_step(model, optimizer, x, y, *, weights=None, clip=1.):
    """One subfold training step using a caller-provided optimizer."""
    _needs_torch()
    if not np.isfinite(clip) or clip <= 0:
        raise ValueError("invalid clip norm")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, parts = proposal_loss(model(**x), y, weights)
    if not loss.isfinite():
        raise FloatingPointError("nonfinite proposal loss")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()
    return dict(total=float(loss.detach()), **{k:float(v.detach()) for k,v in parts.items()})
