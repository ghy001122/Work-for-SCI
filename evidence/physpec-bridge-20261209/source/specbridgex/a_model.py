"""A-line retrieval, donor graph, frequency router, and birth renderers."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .a_data import measured_peaks
from .shared import IRTokens, active_donor_support, make_transfer


def masked_softmax(x, valid):
    weights = x.masked_fill(~valid, -1e6).softmax(-1) * valid
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)


def entmax15(logits, legal):
    """Exact alpha=1.5 threshold on the full last dimension, in FP32."""
    x = logits.float() / 2
    x = x.masked_fill(~legal, -1e4)
    x = x - x.amax(-1, keepdim=True)
    sorted_x = x.sort(descending=True, dim=-1).values
    ranks = torch.arange(1, x.shape[-1]+1, dtype=x.dtype, device=x.device)
    mean = sorted_x.cumsum(-1) / ranks
    spread = sorted_x.square().cumsum(-1) / ranks - mean.square()
    delta = ((1 - ranks * spread) / ranks).clamp_min(1e-12)
    tau = mean - delta.sqrt()
    supported = (tau <= sorted_x) & (ranks <= legal.sum(-1, keepdim=True))
    ix = (supported.sum(-1, keepdim=True)-1).clamp_min(0)
    weight = (x - tau.gather(-1, ix)).clamp_min(0).square() * legal
    # Empty subgroup is permitted; the outer layer always contains Null.
    return weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)


def hierarchical_weights(logits, valid, library, null, top_three):
    if top_three is not None:
        ok = valid.any(1)
        score = (logits * valid).sum(1) / valid.sum(1).clamp_min(1)
        rank = torch.argsort(score.masked_fill(~ok,-1e6), descending=True, stable=True)
        keep = torch.zeros_like(ok).scatter_(1, rank[:, :top_three], True)
        valid = valid & keep[:, None]
    ix = library.padded_groups
    member = valid[:, :, ix] & library.groups_valid
    inside = logits[:, :, ix]
    count = member.sum(-1)
    log_mean_exp = torch.logsumexp(inside.masked_fill(~member,-1e4), -1) - count.clamp_min(1).log()
    outer = entmax15(torch.cat([log_mean_exp, null[...,None]],-1),
                     torch.cat((count>0, torch.ones_like(null[...,None],dtype=torch.bool)),-1))
    leaf = entmax15(inside,member) * outer[...,:-1,None]
    gather_ix = ix.reshape(1,1,-1).expand(*logits.shape[:2], -1)
    return logits.new_zeros(logits.shape).scatter_add(-1,gather_ix,leaf.flatten(-2)), outer[...,-1]


def make_bands(grid, edges):
    index = torch.bucketize(grid, grid.new_tensor(edges[1:-1]), right=True)
    basis = F.one_hot(index, len(edges)-1).T.float()
    for b, edge in enumerate(edges[1:-1]):
        span = torch.abs(grid - edge) < 8
        step = (.5-.5*torch.cos(math.pi*(grid[span]-(edge-8))/16))
        basis[b, span] = 1-step
        basis[b+1, span] = step
    return basis


def harmonic_windows(x, observed, grid):
    """Visible high-band windows; stop at their original contiguous measurement boundary."""
    rows = []
    for signal, mask in zip(x.detach().cpu().numpy(), observed.detach().cpu().numpy()):
        peaks = sorted(measured_peaks(signal, mask, .035), key=lambda p: (-p[2],p[0]))[:3]
        rows.append([374+2*p[0] for p in peaks] + [-1.]*(3-len(peaks)))
    anchors = x.new_tensor(rows)
    raw = torch.cat((2*grid[None,None].expand(len(x),1,-1),
                     anchors[:,:,None]+grid[None,None],
                     (anchors[:,:,None]-grid[None,None]).abs()),1)
    use = torch.cat((torch.ones_like(anchors[:,:1],dtype=torch.bool), anchors>=0, anchors>=0),1)
    index = ((raw - 374.) / 2).round().long()
    center = index.clamp(0,x.shape[-1]-1)
    legal = (raw>=1600)&(raw<=4000)&(grid>=800)&use[...,None]
    valid_center = observed.gather(1,center.flatten(1)).reshape_as(legal)
    delta = torch.arange(-12,13,device=x.device)
    where = index[...,None]+delta
    inside = (where>=613)&(where<x.shape[-1])
    where = where.clamp(0,x.shape[-1]-1)
    span = (~observed).cumsum(1)
    pos = span.gather(1,where.flatten(1)).reshape_as(where)
    center_span = span.gather(1,center.flatten(1)).reshape_as(legal)
    obs = observed.gather(1,where.flatten(1)).reshape_as(where)
    window = legal[...,None]&valid_center[...,None]&inside&obs&(pos==center_span[...,None])
    weight = window * torch.exp(-.5*(delta.float()/4).square())
    value = x.gather(1,where.flatten(1)).reshape_as(where)
    energy = (value*weight).sum(-1)/weight.sum(-1).clamp_min(1e-8)
    present = window.any(-1)
    return energy.sum(1)/present.sum(1).clamp_min(1), present


def blur(spectrum, mask, kernel):
    mask = mask.to(spectrum.dtype)
    pad = kernel.shape[-1]//2
    smooth = F.conv1d((spectrum*mask)[:,None],kernel,padding=pad)[:,0]
    normalizer = F.conv1d(mask[:,None],kernel,padding=pad)[:,0]
    return smooth/normalizer.clamp_min(1e-8)


def at_rows(tokens, rows):
    return IRTokens(tokens.tokens[rows], tokens.valid[rows], tokens.centers_cm)


class PeakGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.node = nn.Linear(38,32)
        self.qkv = nn.Linear(32,96)
        self.out = nn.Linear(32,32)
        self.keep = nn.Linear(32,1)
        nn.init.constant_(self.keep.bias, 1.4)

    def forward(self, delta, attributes, center, valid):
        active = F.gelu(self.node(torch.cat((delta,attributes),-1)))
        p,j,_ = active.shape
        q,k,v = (s.reshape(p,j,4,8).transpose(1,2) for s in self.qkv(active).chunk(3,-1))
        d = (center[:,:,None]-center[:,None,:]).abs()
        d = d.masked_fill(~valid[:,None],1e6)
        d = d.masked_fill(torch.eye(j,dtype=torch.bool,device=q.device),1e6)
        picked = d.topk(min(4,j),largest=False).indices
        selected = torch.zeros_like(d,dtype=torch.bool).scatter_(-1,picked,True)
        allowed = selected & (d < 1e5) & valid[...,None]
        affinity = torch.einsum("phid,phjd->phij",q,k)/(8.**.5)
        weights = masked_softmax(affinity,allowed[:,None])
        nearby = (weights @ v).transpose(1,2).reshape(p,j,32)
        out = active+self.out(nearby)
        return self.keep(out).squeeze(-1).sigmoid()*valid, delta+out


class Bridge(nn.Module):
    def __init__(self, arm, variant, config):
        super().__init__()
        self.arm = arm
        self.variant = variant
        self.mode = config["flagships"][arm]["shift"] if variant != "shared_kernel" else "shared"
        expected_mode = "shared" if arm in ("F1","F2") or variant=="shared_kernel" else "conditional"
        if self.mode != expected_mode:
            raise ValueError("Bad shift mode")
        self.birth = config["flagships"][arm]["birth"]
        if variant in ("birth_off","free_residual"):
            self.birth = "none"
        self.top3 = 3 if config["flagships"][arm]["candidate_pool"] == "learned_top3" else None
        self.transfer = make_transfer()
        self.band_queries = nn.Parameter(torch.randn(8,32)*.06)
        self.key = nn.Linear(32,32)
        self.util = nn.Sequential(nn.Linear(35,32),nn.GELU(),nn.Linear(32,3))
        self.harmonic_gain = nn.Parameter(torch.tensor(.1))
        self.null = nn.Linear(32,1)
        self.graph = PeakGraph()
        self.route = nn.Sequential(nn.Linear(6,16), nn.GELU(), nn.Linear(16,6))
        self.adapt = nn.Parameter(torch.zeros(2,2,1,3),requires_grad=False)
        self.birth_gate = nn.Parameter(torch.ones(()),requires_grad=self.birth!="none")
        self.dropout = float(config["train"]["dropout_draft"])
        self.graph_chunk = 48
        self.score_chunk = 24
        self.minimum_coverage = float(config["attention"]["min_donor_observed"])
        self.birth_head = nn.Sequential(nn.Linear(36,32),nn.GELU(),nn.Linear(32,4))
        nn.init.zeros_(self.birth_head[-1].bias)
        nn.init.zeros_(self.birth_head[-1].weight)
        self.birth_shift = nn.Linear(32,1)
        nn.init.zeros_(self.birth_shift.weight)
        nn.init.zeros_(self.birth_shift.bias)
        if variant == "free_residual":
            self.residual = nn.Sequential(nn.Conv1d(34,8,5,padding=2),nn.GELU(),
                                          nn.Conv1d(8,1,3,padding=1))
        grid = torch.arange(180.,1430.,2.)
        self.register_buffer("grid",grid)
        self.register_buffer("bands",make_bands(grid,config["raman_band_edges"]))
        blur_grid = torch.arange(-36.,37.)
        self.register_buffer("smoother",torch.exp(-.5*(blur_grid/12).square())[None,None])
        anchor_left = torch.arange(78).float().repeat_interleave(2)*16+180
        self.register_buffer("anchor_left",anchor_left)
        self.register_buffer("anchor_inner", torch.tensor([.25,.75]).repeat(78))
        self.register_buffer("dictionary_ir", torch.empty((0,1814)))
        self.register_buffer("dictionary_meta",torch.empty((0,4)))
        self.register_buffer("training_area",torch.tensor(1.))
        self.register_buffer("birth_logit",torch.tensor(math.log(.1/.9)))

    def _bands(self, t):
        weights = masked_softmax(torch.einsum("hd,qtd->qht",self.band_queries,t.tokens)/math.sqrt(32),
                                 t.valid[:,None])
        return torch.einsum("qht,qtd->qhd",weights,t.tokens)

    def retrieve(self,x,m,library,allowed,reference):
        query = self.transfer["encoder"](x,m)
        q,d = self._bands(query),self._bands(reference)
        harmonic, windows = harmonic_windows(x,m,self.grid)
        bias = (harmonic @ self.bands.T)/self.bands.sum(-1)
        q = q * (1 + self.harmonic_gain * bias[...,None])
        null = self.null(q).squeeze(-1)
        logits, utilities = [], []
        # Each tile only computes scores. Normalization is performed once after concatenation.
        for a in range(0, len(library.x), self.score_chunk):
            sl = slice(a,a+self.score_chunk)
            mx = m[:,None] & library.imask[None,sl]
            support = mx.sum(-1)
            dist = (((x[:,None] - library.x[None,sl]).square()*mx).sum(-1)
                    /support.clamp_min(1)).clamp_min(0).sqrt()
            difference = q[:,:,None] - d[sl].permute(1,0,2)[None]
            aux = torch.stack((dist, support.float()/m.shape[-1], (support>0).float()),-1)
            attn = torch.einsum("nhd,khd->nhk",q,self.key(d[sl]))/math.sqrt(32)
            head = self.util(torch.cat((difference,aux[:,None].expand(-1,8,-1,-1)),-1))
            utilities.append(head)
            logits.append(attn+head[...,0]-head[...,1]-head[...,2])
        utility = torch.cat(utilities,dim=2)
        u = torch.cat(logits,dim=2)
        coverage = (library.mask.float() @ self.bands.T)/self.bands.sum(-1)
        legal = allowed[:,None] & (coverage.T[None]>=self.minimum_coverage)
        legal = legal & (m.float() @ library.imask.T.float() > 0)[:,None]
        a, null = hierarchical_weights(u, legal, library, null, self.top3)
        return query, a, null, utility, u, legal, harmonic, windows

    def transport(self, q, ref, library, full_weight, pair_index, identity=False):
        shape = (len(q.tokens),len(self.grid))
        output = q.tokens.new_zeros(shape)
        confident = output.clone()
        kernels, centres, kept, positions, removal = [], [], [], [], []
        for ix in pair_index.split(self.graph_chunk):
            if not len(ix):
                continue
            a,b = ix.T
            observed_peak = library.peaks[b]
            peak_center = library.centres[b]
            delta = self.transfer["shift_head"].peak_features(at_rows(q,a),at_rows(ref,b),
                                                               peak_center,observed_peak)
            keep, graph = self.graph(delta, library.features[b], peak_center, observed_peak)
            applied = keep if not identity else observed_peak.float()
            kernel, shifts = self.transfer["shift_head"](graph, observed_peak, mode=self.mode)
            if identity:
                kernel = F.one_hot(torch.full_like(observed_peak,4,dtype=torch.long),9).float()
                shifts = torch.zeros_like(shifts)
            mass = library.parts[b]*full_weight[a,b,None]
            target = library.shift[b].flatten(1)
            render = torch.einsum("pjl,pjd->pdl", mass*applied[...,None],kernel).flatten(1)
            moved = torch.zeros((len(ix),len(self.grid)),device=target.device).scatter_add(1,target,render)
            contribution = moved + library.residue[b]*full_weight[a,b]
            output = output.index_add(0,a,contribution)
            weighted = torch.einsum("pjl,pjd->pdl",mass*applied.square()[...,None],kernel).flatten(1)
            confidence = torch.zeros_like(moved).scatter_add(1,target,weighted)
            confident = confident.index_add(0,a,confidence)
            centres.append(peak_center); kept.append(keep); positions.append(shifts); kernels.append(kernel)
            removal.append(2*(mass*(1-applied[...,None])).sum((1,2)))
        empty = output.new_zeros((0,32))
        cat = lambda values: torch.cat(values) if values else empty
        return dict(edit=output, confidence=confident, pairs=pair_index, keep=cat(kept),
                    peak_cm=cat(centres), shift=cat(positions),
                    kernel=torch.cat(kernels) if kernels else empty.unsqueeze(-1).expand(0,32,9),
                    removed_area=torch.cat(removal) if removal else output.new_zeros(0))

    def _birth(self,x,m,query,base):
        if self.birth == "none":
            zero = base.new_zeros((len(base),0))
            return zero,zero,zero,zero,base.new_zeros((len(base),0,len(self.grid)))
        if self.birth == "fine_anchor":
            ctr = self.anchor_left + 16*self.anchor_inner
            centre = ctr[None].expand(len(x),-1)
            activation = torch.ones_like(centre)
            source_area = self.training_area
            saved_width = torch.full_like(centre,12.)
            valid_anchor = torch.ones_like(centre,dtype=torch.bool)
        else:
            atom = self.dictionary_meta
            rank = len(atom)//3
            ir = self.dictionary_ir
            if not rank:
                raise ValueError("NMF birth requires the training-side dictionary")
            lipschitz = ir.square().sum().clamp_min(1e-5)
            h = x.new_zeros((len(x), len(ir)))
            for _ in range(32):
                error = (h @ ir-x)*m
                h = (h-(error @ ir.T+5e-4)/lipschitz).clamp_min(0.)
            activation = h[:,:rank,None].expand(-1,-1,3).reshape(len(x),-1)
            centre = atom[:,0][None].expand(len(x),-1)
            source_area = atom[:,1][None]
            saved_width = torch.full_like(centre,12.)
            valid_anchor = atom[:,3].bool()[None].expand_as(centre)
        position = ((centre-180)/2).round().long().clamp(0,len(self.grid)-1)
        local = base.gather(1,position)
        near = (base.gather(1,(position+4).clamp_max(len(self.grid)-1))-
                base.gather(1,(position-4).clamp_min(0))).abs()
        score = -(query.centers_cm[None,None]-centre[...,None]).abs()/50
        token = masked_softmax(score,query.valid[:,None]) @ query.tokens
        f = torch.cat((token,torch.stack((activation,local,near,(centre-180)/1248),-1)),-1)
        raw = self.birth_head(f)
        if self.birth == "fine_anchor":
            fixed_logit = torch.logit(self.anchor_inner)
            centre = self.anchor_left + 16*(fixed_logit+raw[...,0]).sigmoid()
            centre = centre.clamp(max=1428.)
        else:
            # Pool the components belonging to the same atom before the shared shift.
            shared_delta = self.birth_shift(token.reshape(len(x),rank,3,32).mean(2))
            centre = centre + (8*shared_delta.tanh()).expand(-1,-1,3).reshape_as(centre)
        valid_anchor = valid_anchor & (centre>=180) & (centre<=1428) & m.any(1,keepdim=True)
        p = (raw[...,1]+self.birth_logit).sigmoid()*valid_anchor
        area = F.softplus(raw[...,2]+.54132485)*source_area*activation
        width = 6 + 34*(torch.logit(((saved_width-6)/34).clamp(.002,.998))+raw[...,3]).sigmoid()
        density = torch.exp(-.5*((self.grid-centre[...,None])/(width[...,None]/2.354820045))**2)
        density = density/(2*density.sum(-1,keepdim=True).clamp_min(1e-7))
        return centre,p,area,width,density

    def forward(self,x,m,b,library,allowed,*,reference=None,frozen=None,drop=False,
                approximate=None,dense=False,identity=False,disable_birth=False,prepare_only=False):
        if reference is None:
            reference = self.transfer["encoder"](library.x,library.imask)
        if b is None:
            mean = library.mean[None].expand(len(x),-1)
            b = blur(mean,library.mean_mask[None].expand_as(mean),self.smoother)
        if frozen is None:
            q,a,null,u,logits,legal,harmonic,windows = self.retrieve(x,m,library,allowed,reference)
        else:
            q = self.transfer["encoder"](x,m)
            a,null,legal = frozen
            u = logits = None
            harmonic, windows = harmonic_windows(x,m,self.grid)
        if drop:
            gone = torch.rand(len(x),device=x.device)<self.dropout
            a = a * (~gone[:,None,None])
            null = torch.where(gone[:,None],torch.ones_like(null),null)
        else:
            gone = torch.zeros(len(x),dtype=torch.bool,device=x.device)
        support = active_donor_support(a,null,approximate)
        graph_pairs = legal.any(dim=1).nonzero() if dense else support.pair_index
        a = support.weights
        weights = (torch.einsum("nhk,hl->nkl",a,self.bands) * library.mask[None]).float()
        w0 = (1-weights.sum(1)).clamp(0,1)
        preedit = (weights * library.y[None]).sum(1)
        graph = self.transport(q,reference,library,weights,graph_pairs,identity=identity)
        donor = graph["edit"] + w0*b
        mean = library.mean[None].expand(len(x),-1)
        weighted_square = (weights * library.y[None].square()).sum(1)
        mass = 1-w0
        variance = (weighted_square/mass.clamp_min(1e-8)-(preedit/mass.clamp_min(1e-8)).square()).clamp_min(0)
        band_mean = lambda x: x @ self.bands.T / self.bands.sum(-1)
        ctx = torch.stack((band_mean(mass), band_mean(variance), support.null_weight, a.square().sum(-1),
                           m.float().mean(1,keepdim=True).expand(-1,8),
                           band_mean(harmonic)),dim=-1)
        blind = (w0>=.5) | (mass<=0)
        stacked = torch.stack((b,donor,mean),1)
        observed = torch.stack((torch.ones_like(blind),torch.ones_like(blind),
                                library.mean_mask[None].expand_as(blind)),1)
        lows = blur(stacked.flatten(0,1),observed.flatten(0,1),self.smoother).reshape_as(stacked)
        prep = dict(ctx=ctx,x=x,m=m,q=q,blind=blind,donor=donor,stacked=stacked,lows=lows)
        extra = dict(preedit=preedit,preedit_mass=mass,tokens=q,weights=a,null=support.null_weight,legal=legal,
                     utility=u,logits=logits,drop_count=int(gone.sum()),harmonic_windows=windows,
                     dropped_mass=support.dropped_mass,**graph)
        if prepare_only:
            return prep,extra
        return {**self.render_context(prep,extra,disable_birth),**extra}

    def render_context(self,prep,extra,disable_birth=False):
        ctx,x,m,q,blind,donor,stacked,lows = (prep[k] for k in ("ctx","x","m","q","blind","donor","stacked","lows"))
        raw = self.route(ctx).reshape(len(x),8,2,3).permute(0,2,1,3)
        ctx_summary = ctx[...,:2].mean(-1)
        raw = raw + self.adapt[0][None] + self.adapt[1][None]*ctx_summary[:,None,:,None]
        band_weights = raw.softmax(-1)
        point_weights = torch.einsum("nrhc,hl->nrcl",band_weights,self.bands)
        high_allowed = torch.stack((torch.ones_like(blind),torch.ones_like(blind),blind),1)
        high = point_weights[:,1]*high_allowed
        high = high/high.sum(1,keepdim=True).clamp_min(1e-8)
        base = ((point_weights[:,0]*lows).sum(1)+(high*(stacked-lows)).sum(1)).relu()
        if self.variant == "free_residual":
            v = (q.tokens*q.valid[...,None]).sum(1)/q.valid.sum(1,keepdim=True).clamp_min(1)
            signed = self.residual(torch.cat((v[...,None].expand(-1,-1,len(self.grid)),
                                             base[:,None],donor[:,None]),1)).squeeze(1)
            base=(base+signed).clamp_min(0)
        if disable_birth:
            centre = p = area = width = base.new_zeros((len(base),0))
            density = base.new_zeros((len(base),0,len(self.grid)))
        else:
            centre, p, area, width, density = self._birth(x,m,q,base)
        birth_parts = (p*area*self.birth_gate)[...,None]*density
        # Blended source score used for low-threshold decomposition, never uses query Raman.
        edited_mass = extra["edit"]
        foreground = (point_weights[:,0,1]+high[:,1])*.5
        source_fraction = (foreground*edited_mass/base.clamp_min(1e-6)).clamp(0,1)
        model_score = extra["confidence"]/edited_mass.clamp_min(1e-8)
        return dict(spectrum=base+birth_parts.sum(1),base=base,
                    model_score=model_score,source_fraction=source_fraction,band=band_weights,blind=blind,
                    high=high,low=point_weights[:,0],birth_parts=birth_parts,birth_probability=p,area=area,
                    centre=centre,width=width)
