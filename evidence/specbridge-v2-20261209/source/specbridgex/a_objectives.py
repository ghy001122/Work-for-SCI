"""Training-side A-line labels, phase-weighted losses and IR-swap diagnostics."""

import numpy as np
import torch
from torch.nn import functional as F

from scripts.sbx_training_ops import peak_geometry
from .a_data import measured_peaks, swap_rows, tensor
from .a_release import peak_match


def _masked_mean(x, mask, axis=-1):
    return (x*mask).sum(axis)/mask.sum(axis).clamp_min(1)


def nearest_ir(data, queries, candidates):
    common = data.ir_mask[queries,None] & data.ir_mask[candidates][None]
    denominator = common.sum(-1)
    distance = np.sum((data.ir[queries,None]-data.ir[candidates][None])**2*common,axis=-1)
    distance = np.sqrt(distance / np.maximum(denominator,1))
    valid = (denominator>0) & (data.species[queries,None] != data.species[candidates][None])
    valid &= (data.source_ids[queries,None] != data.source_ids[candidates][None])
    return distance, valid


def utility_labels(data, rows, lib, edges):
    """All legal ordered specimen pairs with jointly normalized TP/FP/RMSE changes."""
    count = len(rows)
    k = len(lib.indices)
    curve = np.zeros((count,8,k,3),dtype="f")
    full = np.zeros((count,k,3),dtype="f")
    distance, allowed = nearest_ir(data,rows,lib.indices)
    grid_bands = np.clip(np.searchsorted(edges,data.axis,side="right")-1,0,7)
    library_y = data.raman[lib.indices]
    library_mask = data.mask[lib.indices]
    for i, row in enumerate(rows):
        candidate = np.flatnonzero(allowed[i])
        if not len(candidate):
            continue
        reference = candidate[np.argmin(distance[i,candidate])]
        mean, available = [], []
        for species in np.unique(data.species[lib.indices[candidate]]):
            group = candidate[data.species[lib.indices[candidate]]==species]
            observed = library_mask[group].sum(0)
            mean.append(library_y[group].sum(0)/np.maximum(1,observed))
            available.append(observed>0)
        average = np.sum(mean,0)/np.maximum(1,np.sum(available,0))
        mask = data.mask[row]
        y = data.raman[row]
        true_peaks = np.asarray([p[0] for p in measured_peaks(y,mask)],dtype=int)
        for j in candidate:
            pred = np.where(library_mask[j],.5*(library_y[j]+average),average)
            peaks = np.asarray([p[0] for p in measured_peaks(pred,mask)],dtype=int)
            tp, hits = peak_match(true_peaks,peaks)
            wrong = np.ones(len(peaks),dtype=bool)
            wrong[hits] = False
            sq = (pred-y)**2
            full[i,j] = len(tp), int(wrong.sum()), np.sqrt(sq[mask].mean())
            curve[i,:,j,0] = np.bincount(grid_bands[true_peaks[tp]],minlength=8)
            curve[i,:,j,1] = np.bincount(grid_bands[peaks[wrong]],minlength=8)
            r = np.bincount(grid_bands[mask],weights=sq[mask],minlength=8)
            c = np.bincount(grid_bands[mask],minlength=8)
            curve[i,:,j,2] = np.sqrt(r/np.maximum(c,1))
        full[i,candidate] -= full[i,reference].copy()
        curve[i,:,candidate] -= curve[i,:,reference].copy()
    selector = np.broadcast_to(allowed[:,None],curve.shape[:3])
    sample = curve[selector]
    if not len(sample):
        raise ValueError("Missing heterospecies utility supervision")
    scale = np.maximum(np.percentile(sample,75,axis=0)-np.percentile(sample,25,axis=0),[1.,1.,.001])
    tag = dict(ordered_pairs=int(allowed.sum()), robust_scales=scale.tolist(), per_query_pairs=allowed.sum(1).tolist(),
               whole_mean_deltas=full[allowed].mean(0).tolist())
    return tensor((curve/scale).astype("f"),lib.y.device), tag


def batch_truth(data, ix, device, draft=None):
    y = tensor(data.raman[ix],device)
    mask = tensor(data.mask[ix],device)
    species = tensor(data.codes[ix],device)
    peak_list = [measured_peaks(values,seen) for values,seen in zip(data.raman[ix],data.mask[ix])]
    event_region = np.zeros_like(data.mask[ix])
    target = []
    for i,row in enumerate(peak_list):
        yy = data.raman[ix[i]]
        idx = np.asarray([p[0] for p in row],dtype=int)
        for centre in idx:
            left = centre
            right = centre+1
            while left>max(0,centre-4) and data.mask[ix[i],left-1]:
                left-=1
            while right<min(len(yy),centre+5) and data.mask[ix[i],right]:
                right+=1
            event_region[i,left:right]=True
        if draft is None:
            remain = np.arange(len(idx))
        else:
            p0 = [p[0] for p in measured_peaks(draft[i],data.mask[ix[i]])]
            matched,_ = peak_match(idx,p0)
            remain = np.setdiff1d(np.arange(len(idx)),matched)
        residue = yy if draft is None else np.maximum(yy - draft[i],0)
        items = []
        for j in remain:
            center,w,_,a,b = row[j]
            if j>0:
                a = max(a,(row[j-1][0]+center)//2)
            if j<len(row)-1:
                b = min(b,(row[j+1][0]+center)//2)
            width = 2*w
            widths = measured_peaks(residue[a:b+1],data.mask[ix[i],a:b+1],.005)
            if widths:
                width = 2*min(widths,key=lambda p:abs(p[0]+a-center))[1]
            items.append((center, float(2*residue[a:b+1].sum()),width,
                          bool(widths and min(center-a,b-center)>=2)))
        target.append(items)
    return y,mask,species,peak_list,tensor(event_region,device),target


def _editor_loss(out, lib, peaks, masks):
    valid = lib.peaks[out["pairs"][:,1]]
    keep = out["keep"]
    shift = out["shift"]
    zero = out["spectrum"].sum()*0
    if not len(keep):
        return zero,zero
    target = np.zeros(keep.shape,dtype="f")
    delta = target.copy()
    neutral = np.zeros(keep.shape,dtype=bool)
    center = ((out["peak_cm"].detach().cpu().numpy()-180)/2).round().astype(int)
    legal = valid.cpu().numpy()
    mask = masks.cpu().numpy()
    for p,(q,_) in enumerate(out["pairs"].detach().cpu().numpy()):
        centres = center[p]
        candidates = np.flatnonzero(legal[p] & mask[q,centres])
        true = np.asarray([k[0] for k in peaks[q]])
        ti,pj = peak_match(true,centres[candidates],tolerance=4)
        hit = candidates[pj]
        target[p,hit] = 1.
        delta[p,hit] = (true[ti]-centres[hit])/4.
        neutral[p,candidates] = True
    dev = keep.device
    match = tensor(target,dev)
    eligible = tensor(neutral,dev)
    error = F.binary_cross_entropy(keep.clamp(1e-6,1-1e-6),match,reduction="none")
    sel = F.smooth_l1_loss(shift/8,tensor(delta,dev),reduction="none")
    q = out["pairs"][:,0]
    # The primary sampler takes no duplicate species per minibatch.
    totkeep = out["spectrum"].new_zeros(len(peaks)).index_add(0,q,(error*eligible).sum(1))
    numkeep = out["spectrum"].new_zeros(len(peaks)).index_add(0,q,eligible.sum(1).float())
    totshift = out["spectrum"].new_zeros(len(peaks)).index_add(0,q,(sel*match).sum(1))
    numshift = out["spectrum"].new_zeros(len(peaks)).index_add(0,q,match.sum(1))
    return ((totkeep/numkeep.clamp_min(1)).sum()/(numkeep>0).sum().clamp_min(1),
            (totshift/numshift.clamp_min(1)).sum()/(numshift>0).sum().clamp_min(1))


def _birth_losses(out, targets, mask, groups, area_median):
    probability, centre, area, width = (out[k] for k in ("birth_probability","centre","area","width"))
    zero = out["spectrum"].sum()*0
    if not probability.numel():
        return zero,zero,dict(unreachable=0,true_events=0)
    cmd = centre.detach().cpu().numpy()
    known = mask.detach().cpu().numpy()
    active = (probability > 0).detach().cpu().numpy()
    c0 = np.clip(((cmd-180)/2).round().astype(int),0,624)
    event = np.zeros_like(cmd)
    labels = np.zeros((*cmd.shape,4),dtype="f")
    eligible = np.take_along_axis(known,c0,axis=1) & active
    missing = 0
    for i,rows in enumerate(targets):
        if not rows:
            continue
        v = np.asarray(rows)
        normalized = (cmd[i]-180)/2
        slots = np.flatnonzero(eligible[i])
        it,j = peak_match(v[:,0],normalized[slots],tolerance=8)
        j = slots[j]
        labels[i,j] = v[it]
        event[i,j] = 1
        missing += len(v)-len(j)
    dev = probability.device
    z, truth = tensor(event,dev), tensor(labels,dev)
    selected = tensor(eligible,dev)
    p = probability.clamp(1e-6,1-1e-6)
    focal = -z*p.log() - (1-z)*p.square()*torch.log1p(-p)
    bce = _masked_mean(focal,selected)
    dice = 1-(2*(p*z*selected).sum(1)+1)/(((p+z)*selected).sum(1)+1)
    centre_loss = F.smooth_l1_loss((centre-180)/8,truth[...,0]/4,reduction="none")
    area_loss = F.smooth_l1_loss((area/area_median).log1p(),
                                 (truth[...,1]/area_median).log1p(),reduction="none")
    width_loss = F.smooth_l1_loss((width/12).log(),(truth[...,2].clamp_min(1)/12).log(),reduction="none")
    width_applicable = truth[...,3]*z
    spectral = ((z*(centre_loss+area_loss)+.5*width_loss*width_applicable).sum(1)
                /(2*z.sum(1)+.5*width_applicable.sum(1)).clamp_min(1))
    return ((.8*bce+.2*dice).sum()/selected.any(1).sum().clamp_min(1),
            spectral.sum()/(z.sum(1)>0).sum().clamp_min(1),dict(unreachable=missing,true_events=sum(map(len,targets))))


def _nce(spectrum,y,mask,groups):
    terms, valid_negatives = [], 0
    for i in range(len(y)):
        same = groups == groups[i]
        # Remove disjoint rows before building the single common mask for the whole denominator.
        enough = (mask & mask[i]).sum(1)>=64
        keep = torch.nonzero(~same & enough).flatten()
        shared = mask[i]
        accepted = []
        for k in keep:
            common = shared & mask[k]
            if int(common.sum())>=64:
                shared = common
                accepted.append(k)
        if not accepted:
            continue
        ix = torch.stack(accepted)
        p, ref = spectrum[i,shared],y[i,shared]
        neg = y[ix][:,shared]
        pos = F.cosine_similarity(p,ref,dim=0)/.10
        cmp = F.cosine_similarity(p[None],neg,dim=1)/.10
        confusion = F.cosine_similarity(ref[None],neg,dim=1)
        eta = ((1-confusion)/.25).clamp(.1,1)
        terms.append(torch.logsumexp(torch.cat((pos[None],cmp+eta.log())),dim=0)-pos)
        valid_negatives+=len(accepted)
    value = torch.stack(terms).mean() if terms else spectrum.sum()*0.
    return value,valid_negatives


def objective(model,data,indices,lib,b,labels,config,*,draft=None,drop=True,gen=None,phase="joint"):
    device = lib.y.device
    x = tensor(data.ir[indices],device)
    mask = tensor(data.ir_mask[indices],device)
    allowed = data.utility_input(indices,lib)
    reference = model.transfer["encoder"](lib.x,lib.imask)
    out = model(x,mask,b,lib,allowed,reference=reference,drop=drop,disable_birth=phase=="editor")
    y,my,codes,pk,region,targets = batch_truth(data,indices,device,draft)
    spectrum = out["spectrum"]
    norms = config["loss"]
    mse = _masked_mean((y-spectrum).square(),my).mean()
    geometry = peak_geometry(spectrum,y,my,codes)
    keep, shift = _editor_loss(out,lib,pk,my)
    zero = spectrum.sum()*0
    event,shape,birth_data = _birth_losses(out,targets,my,codes,model.training_area.clamp_min(.01))
    target = labels
    relevant = out["legal"]
    allowed_elements = relevant.sum().clamp_min(1)
    reg = F.smooth_l1_loss(out["utility"],target,reduction="none").mean(-1)
    utility = (reg*relevant).sum()/allowed_elements*.5
    ranking = target[...,0]-target[...,1]-target[...,2]
    # Compare top, near-Raman-conflict and uniformly sampled legal alternatives.
    i_best = ranking.masked_fill(~relevant,-1e6).argmax(-1,keepdim=True)
    i_worst = ranking.masked_fill(~relevant,1e6).argmin(-1,keepdim=True)
    random_order = torch.rand(ranking.shape,device=device,generator=gen)
    i_alt = random_order.masked_fill(~relevant,-1e6).argmax(-1,keepdim=True)
    for lhs,rhs in ((i_best,i_worst),(i_best,i_alt),(i_alt,i_worst)):
        label = ranking.gather(-1,lhs)-ranking.gather(-1,rhs)
        delta = out["logits"].gather(-1,lhs)-out["logits"].gather(-1,rhs)
        valid = (label.abs()>1e-6)&relevant.any(-1,keepdim=True)
        utility = utility + (F.softplus(-label.sign()*delta)*valid).sum()/valid.sum().clamp_min(1)/3
    terms = dict(mse=mse*norms["masked_mse"],keep_bce=keep*norms["keep_bce"],
                 shift=shift*norms["shift"],utility=utility*norms["utility"],
                 max_avg=geometry.maxavg*config["geometry"]["max_avg"]["weight"],
                 first_difference=geometry.first_difference*config["geometry"]["first_difference"]["weight"],
                 swap=zero,nce=zero)
    meta = dict(drop_count=out["drop_count"],eligible_swap=0,hinge_active=0,valid_negatives=0,birth=birth_data)
    if phase == "joint":
        swapped, partner, shared = swap_rows(data.ir[indices],data.ir_mask[indices],data.species[indices])
        wrong_input = tensor(swapped,device)
        wrong = model(wrong_input,mask,b,lib,allowed,reference=reference,
                      frozen=(out["weights"].detach(),out["null"].detach(),out["legal"]))
        error = _masked_mean((spectrum-y).abs(),region)
        wrong_error = _masked_mean((wrong["spectrum"]-y).abs(),region)
        active = []
        for a,k in enumerate(partner):
            pa,pb = [p[0] for p in pk[a]],[p[0] for p in pk[k]]
            hits,_ = peak_match(pa,pb)
            active.append(a!=k and (len(hits)<len(pa) or len(hits)<len(pb)))
        valid = tensor(np.asarray(active),device)&region.any(1)
        hinge = (norms["swap_margin"]+error-wrong_error.detach()).relu()
        terms["swap"] = norms["swap"]*(hinge*valid).sum()/valid.sum().clamp_min(1)
        nce, valid_negatives = _nce(spectrum,y,my,codes)
        terms["nce"] = norms["cosine_nce"]*nce
        meta.update(eligible_swap=int(valid.sum()),hinge_active=int(((hinge>0)&valid).sum()),
                    valid_negatives=valid_negatives,swap_changed_l1=float((x-wrong_input).abs().sum()),
                    swap_overlap=int(shared.sum()))
        out["wrong"] = wrong["spectrum"]
        out["swapped_input"] = wrong_input
        out["wrong_weights"] = wrong["weights"]
        if model.birth != "none":
            terms["birth_event"] = norms["birth_event"]*event
            terms["birth_shape"] = norms["birth_shape"]*shape
    return terms,out,meta
