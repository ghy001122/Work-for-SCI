"""V5 arbiter. Inference uses generated spectra, fields and observable IR/donor summaries.
The macro F1 recurrence follows the project's V4 toppush_union_dp.py,
rewritten for batched PyTorch autograd and any number of candidates.
"""
import numpy as np
try:
    import torch
    from torch import nn
except ImportError:  # permit standalone tests of the exact NumPy reference
    torch = nn = None

LIMITS = (1.171, .960, 550/640)
CONTEXT_NAMES = ("coverage", "gap_low", "gap_mid", "gap_high", "longest_gap",
                 "corr1", "corr2", "corr4", "corr8", "roughness", "donor_entropy",
                 "route_keep", "route_warp", "route_birth")


def observation_context(feed, route):
    """Blind per-row summaries, NumPy in/out. Never use a condition, ID, clean pair or labels.

    The local lag channels and longest-gap calculation are shared with LGRelRouter.
    Low/middle/high are thirds of the IR grid, not thirds of the Raman grid.
    """
    try:
        from .lg_rel_router import local_evidence, _longest_missing
    except ImportError:
        from lg_rel_router import local_evidence, _longest_missing
    x, mask = np.asarray(feed["ir"], np.float32), np.asarray(feed["mask"], bool)
    w = np.asarray(feed["donor_weight"], np.float64)
    z = np.asarray(route, np.float64)
    if (x.ndim != 2 or x.shape[1] != 1814 or not len(x) or mask.shape != x.shape or
            w.ndim != 2 or w.shape[0] != len(x) or not w.shape[1] or z.shape != (len(x), 625, 3)):
        raise ValueError("expected IR/mask [B,1814], donor_weight [B,K], route [B,625,3]")
    if (not np.isfinite(x[mask]).all() or not np.isfinite(w).all() or (w < 0).any() or
            not np.isfinite(z).all() or (z < 0).any() or not np.allclose(z.sum(-1), 1, atol=1e-5)):
        raise ValueError("invalid visible IR, donor weights or route probabilities")
    # Normalized entropy matches the field network, including empty or padded banks.
    w = w / w.sum(1, keepdims=True).clip(min=1e-10)
    entropy = -(w * np.log(w.clip(min=1e-10))).sum(1) / np.log(max(2, w.shape[1]))
    chunks = []
    with torch.no_grad():
        for j in range(0, len(x), 64):
            m = torch.as_tensor(mask[j:j+64])
            a = torch.as_tensor(x[j:j+64]).masked_fill(~m, 0.)
            local, _ = local_evidence(a, m)
            length = m.sum(1).clamp_min(1)
            corr = local[..., 9::2].sum(1) / length[:, None]
            # Only first differences on adjacent measured points. No gap edges.
            pairs = m[:, :-1] & m[:, 1:]
            rough = a.diff(dim=-1).abs().masked_fill(~pairs, 0).sum(1) / pairs.sum(1).clamp_min(1)
            coverage = m.float().mean(1)
            gaps = [1-piece.float().mean(1) for piece in torch.tensor_split(m, 3, dim=1)]
            cols = torch.stack([coverage, *gaps, _longest_missing(m), *corr.unbind(-1), rough], -1)
            chunks.append(cols.numpy())
    out = np.column_stack((np.concatenate(chunks), entropy, z.mean(1))).astype(np.float32)
    if out.shape != (len(x), len(CONTEXT_NAMES)) or not np.isfinite(out).all():
        raise ValueError("nonfinite observation context or wrong width")
    return out


def cell_f1_numpy(prob, tp, fp, n_ref):
    """Exact independent-draw F1 for one species x condition."""
    p, t, f, n = [np.asarray(x, float) for x in (prob, tp, fp, n_ref)]
    if (t.shape != p.shape or f.shape != p.shape or n.shape != (len(p),)
        or p.ndim != 2 or not len(p) or not np.allclose(p.sum(1), 1)
        or not (p >= 0).all() or not (t <= n[:, None]).all()
        or any(not (np.isfinite(x) & (x >= 0) & (x == np.floor(x))).all()
               for x in (t, f, n))):
        raise ValueError("invalid cell")
    z, h = np.ones(1), np.zeros(1)
    for row, hits, counts in zip(p, t, (t + f).astype(int)):
        q = np.bincount(counts, weights=row)
        u = np.bincount(counts, weights=row * hits)
        z, h = np.convolve(z, q), np.convolve(h, q) + np.convolve(z, u)
    if not n.sum():
        return float(z[0])
    return float((2*h/(n.sum()+np.arange(len(z)))).sum())


def _scores(x, valid):
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError("expected nonempty [B,A] logits")
    if valid is None:
        valid = torch.isfinite(x)
    valid = valid.to(device=x.device, dtype=torch.bool)
    if valid.shape != x.shape or not valid[:, 0].all() or not torch.isfinite(x[valid]).all():
        raise ValueError("S must be valid and all valid scores finite")
    return x.masked_fill(~valid, -torch.inf), valid


def hard_select(logits, valid=None):
    """Winner takes one whole spectrum. Equal-best ties fall back to S."""
    x, _ = _scores(logits, valid)
    top, idx = x.max(dim=1)
    return idx.masked_fill((x == top[:, None]).sum(dim=1) > 1, 0)


class SpecArbiter(nn.Module if nn is not None else object):
    """Score five dynamically generated complete spectra. No target metadata."""
    def __init__(self, width=48, dropout=.1):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(20+len(CONTEXT_NAMES), width),
                                   nn.LayerNorm(width), nn.SiLU())
        self.compare = nn.MultiheadAttention(width, 4, dropout=dropout, batch_first=True)
        self.rank = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width//2),
                                  nn.SiLU(), nn.Dropout(dropout), nn.Linear(width//2, 1))

    def forward(self, candidates, p, reliability, valid=None, *, context):
        if (candidates.ndim != 3 or candidates.shape[1:] != (5, 625)
            or p.shape != candidates[:, 0].shape or reliability.shape != p.shape):
            raise ValueError("expected spectra [B,5,625], fields [B,625]")
        ctx = torch.as_tensor(context, device=candidates.device, dtype=torch.float32)
        if ctx.shape != (len(candidates), len(CONTEXT_NAMES)) or not torch.isfinite(ctx).all():
            raise ValueError("missing or invalid observation context")
        if valid is None:
            # The production engine supplies its exact (pre-cast) deduplication mask.
            v = torch.ones_like(candidates[..., 0], dtype=torch.bool)
            for j in range(1, 5):
                v[:, j] = ~(candidates[:, j:j+1] == candidates[:, :j]).all(-1).any(1)
        else:
            v = valid.to(device=candidates.device, dtype=torch.bool)
        if v.shape != candidates.shape[:2] or not v[:, 0].all():
            raise ValueError("bad validity mask or missing S")
        a = candidates.masked_fill(~v[..., None], 0.).float()
        base = a[:, :1]
        pp, r = p[:, None, :].float(), reliability[:, None, :].float()
        d = a-base
        unit = a/a.sum(-1, keepdim=True).clamp_min(1e-7)
        inner = a[..., 1:-1]
        peaks = (inner > a[..., :-2]) & (inner >= a[..., 2:]) & (inner >= .08)
        pc = peaks.float().sum(-1)
        q = peaks.float()/pc[..., None].clamp_min(1)
        weak = (q*(1-pp[..., 1:-1])).sum(-1)
        feats = torch.stack([
            a.mean(-1), a.amax(-1), a.std(-1), a.diff(dim=-1).abs().mean(-1),
            (unit*pp).sum(-1), (unit*r).sum(-1),
            (unit*pp*r).sum(-1), (unit*pp*(1-pp)).sum(-1),
            d.abs().mean(-1), d.amax(-1), -d.amin(-1),
            (d.relu()*pp).sum(-1)/10, ((-d).relu()*pp).sum(-1)/10,
            nn.functional.cosine_similarity(a, base, dim=-1), pc/10, weak,
            (q*r[..., 1:-1]).sum(-1), r.mean(-1).expand_as(pc),
            pp.amax(-1).expand_as(pc), (a.amax(-1) < .10).float()
        ], dim=-1)
        # No candidate ID or learned position. Invalid tokens never contribute keys/values.
        h = self.embed(torch.cat((feats, ctx[:, None, :].expand(-1, 5, -1)), dim=-1))
        cross = self.compare(h, h, h, key_padding_mask=~v, need_weights=False)[0]
        score = self.rank(h + cross).squeeze(-1)
        return _scores(score - score[:, :1], v)[0]


def gallery_margin(candidates, bank, query_species, bank_species, query_ids, bank_ids,
                   common_mask=None):
    """Training-only. Rows without other-specimen positive AND negative return NaN."""
    a, b = candidates.float(), bank.float()
    if common_mask is not None:
        mask = torch.as_tensor(common_mask, device=a.device, dtype=torch.bool)
        if mask.shape != (a.shape[-1],) or not mask.any():
            raise ValueError("provide one nonempty common gallery support mask")
        a, b = a[..., mask], b[..., mask]
    if not len(b):
        return a.new_full(a.shape[:2], float("nan"))
    if any(len(x) != len(a) for x in [query_ids, query_species]) or any(
            len(x) != len(b) for x in [bank_ids, bank_species]):
        raise ValueError("metadata mismatch")
    sim = nn.functional.normalize(a, dim=-1) @ nn.functional.normalize(b, dim=-1).T
    equal = lambda x, y: torch.as_tensor(np.asarray(x)[:, None] == np.asarray(y)[None, :],
                                         device=a.device)
    same = equal(query_species, bank_species)
    legal = ~equal(query_ids, bank_ids)
    pos, neg = legal & same, legal & ~same
    best = lambda m: sim.masked_fill(~m[:, None], -torch.inf).amax(-1)
    return (best(pos)-best(neg)).masked_fill(~(pos.any(-1) & neg.any(-1))[:, None], torch.nan)


def macro_cells(prob, tp, fp, n_ref, groups):
    """Return expected F1 and mFP per sorted cell. No gradient through peak labels."""
    _, index, size = torch.unique(groups, sorted=True, return_inverse=True, return_counts=True)
    nr = torch.zeros_like(size).scatter_add(0, index, n_ref.long())
    offset = size.cumsum(0)-size
    order = index.argsort(stable=True)
    z = prob.new_ones((len(size), 1))
    h = torch.zeros_like(z)
    count = (tp+fp).long()
    largest = int(count.max().item())
    if largest > 625:
        raise ValueError("impossible number of peaks")
    # P(N_pred=j), E[TP 1_{N_pred=j}]. Pad short groups by a zero-count delta.
    for j in range(int(size.max().item())):
        live = (size > j)[:, None]
        k = order[(offset+j).clamp_max(len(order)-1)]
        q = prob[k]
        stay = torch.zeros_like(q)
        stay[:, 0] = 1
        q = torch.where(live, q, stay)
        num = torch.where(live, count[k], 0)
        hit = torch.where(live, tp[k], 0)
        dest = torch.arange(z.shape[1], device=prob.device)[None, :, None]+num[:, None, :]
        buf = prob.new_zeros((len(size), z.shape[1]+largest))
        conv = lambda x: buf.scatter_add(1, dest.flatten(1), (q[:, None, :]*x).flatten(1))
        z, h = conv(z[..., None]), conv(h[..., None]+z[..., None]*hit[:, None, :])
    denom = nr[:, None]+torch.arange(z.shape[1], device=prob.device)
    f1 = torch.where(denom > 0, 2*h/denom.clamp_min(1), z).sum(-1)
    mfp = prob.new_zeros(len(size)).scatter_add(0, index, (prob*fp).sum(-1))/size
    return f1, mfp


def arbiter_loss(logits, tp, fp, n_ref, groups, clean, dual, valid=None, margin=None,
                 *, temperature=.6, clean_weight=.4, rank_weight=.15, retrieval_weight=.12,
                 lost=None, dominant_lost=None, fp_price=.08, loss_price=.25,
                 dominant_price=.45, limits=LIMITS, hard_fraction=.0):
    """Use complete training species x condition cells; include clean and degraded.
    hard_fraction mixes straight-through hard forward with exact expected-value DP.
    """
    x, v = _scores(logits.float(), valid)
    convert = lambda a: torch.as_tensor(a, device=x.device).detach()
    tp, fp, n_ref, groups, clean = map(convert, (tp, fp, n_ref, groups, clean))
    clean = clean.bool()
    if (not 0 <= hard_fraction <= 1 or not temperature > 0 or not 0 <= clean_weight <= 1
        or tp.shape != x.shape or fp.shape != x.shape or any(
            t.shape != (len(x),) for t in [n_ref, clean, groups])):
        raise ValueError("training panel shapes or temperatures")
    tp, fp = [a.masked_fill(~v, 0) for a in (tp, fp)]
    if (any(not (torch.isfinite(a) & (a >= 0) & (a == a.floor())).all()
            for a in (tp.float(), fp.float(), n_ref.float())) or not (tp <= n_ref[:, None]).all()):
        raise ValueError("invalid outcome counts")
    _, rev, num = torch.unique(groups, sorted=True, return_inverse=True, return_counts=True)
    count_clean = torch.zeros_like(num).scatter_add(0, rev, clean.long())
    if ((count_clean > 0) & (count_clean != num)).any() or not clean.any() or clean.all():
        raise ValueError("provide separate species x view cells for both strata")
    cell_clean = count_clean > 0
    weights = torch.where(cell_clean, clean_weight/cell_clean.sum(),
                          (1-clean_weight)/(~cell_clean).sum())
    row_weights = weights[rev]/num[rev]
    p = (x/temperature).softmax(-1)
    if hard_fraction:
        one = nn.functional.one_hot(hard_select(x, v), x.shape[-1]).to(p)
        p = p+hard_fraction*(one-p).detach()
    f1, mfp = macro_cells(p, tp.float(), fp.float(), n_ref, groups)
    prices = convert(dual).to(p)
    if prices.shape != (3,) or not torch.isfinite(prices).all() or (prices < 0).any():
        raise ValueError("dual must contain three nonnegative prices")
    rates = torch.stack((mfp[cell_clean].mean(), mfp[~cell_clean].mean(),
                         (p*fp)[~clean].sum(-1).mean()))
    gap = rates-convert(limits).to(p)
    # Re-detected candidate utility relative to S. Identity losses count even
    # when an equal number of different true lines has been recovered.
    gain = (tp-tp[:, :1]).float()-fp_price*(fp-fp[:, :1]).float()
    for value, price in ((lost, loss_price), (dominant_lost, dominant_price)):
        if value is not None:
            gain -= price*convert(value).to(p).masked_fill(~v, 0)
    loss = -(weights*f1).sum()+prices@gap
    if margin is not None:
        m = convert(margin).to(p)
        include = clean & torch.isfinite(m.masked_fill(~v, 0)).all(-1)
        delta = torch.nan_to_num(m, nan=0.).masked_fill(~v, 0)
        delta = (delta-delta[:, :1])*include[:, None]
        if include.any():
            cnt = torch.zeros_like(num).scatter_add(0, rev, include.long())
            w = include.float()/cnt[rev].clamp_min(1)/(cnt > 0).sum()
            loss -= retrieval_weight*(w*(p*delta).sum(-1)).sum()
        gain += retrieval_weight*delta
    if not torch.isfinite(gain[v]).all():
        raise ValueError("invalid utility labels")
    # Group ties at the maximum instead of assigning an arbitrary class.
    best = gain.masked_fill(~v, -torch.inf).amax(-1, keepdim=True)
    optimal = v & (gain >= best-1e-7)
    regret = (best-gain).clamp_min(0)
    first = torch.logsumexp(x+regret.clamp_max(2), -1)-torch.logsumexp(
        x.masked_fill(~optimal, -torch.inf), -1)
    return loss+rank_weight*(row_weights*first).sum(), gap.detach()


def update_dual(dual, gap, step=.05, cap=3.0):
    """Functional update. Assign the return value to the next epoch's dual."""
    return (dual+step*gap).detach().clamp(0, cap)
