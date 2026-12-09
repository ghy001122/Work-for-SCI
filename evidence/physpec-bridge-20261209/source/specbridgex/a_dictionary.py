"""Training-only masked nonnegative paired dictionary with IR-only activation."""

import numpy as np
from scipy.signal import find_peaks, peak_widths
import torch


def _normalized_rows(w, observed):
    factor = ((w.square()*observed[None]).sum(-1)/observed.sum().clamp_min(1)).sqrt().clamp_min(1e-6)
    return w/factor[:,None],factor


def dictionary(x,m,y,n,codes,rank,seed):
    x,m,y,n = x.clamp_min(0),m.float(),y.clamp_min(0),n.float()
    dev = x.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    _,inverse,counts = torch.unique(codes,return_inverse=True,return_counts=True)
    scale = 1./counts[inverse]
    wx = scale[:,None]*m/m.sum(1,keepdim=True).clamp_min(1)
    wy = scale[:,None]*n/n.sum(1,keepdim=True).clamp_min(1)
    w = torch.rand(rank+4,x.shape[1],generator=gen,device=dev)
    g = torch.rand(rank+4,y.shape[1],generator=gen,device=dev)
    h = torch.rand(len(x),rank+8,generator=gen,device=dev)*.05
    ids = torch.arange(rank+4,device=dev)
    idy = torch.cat((ids[:rank],ids[rank:]+4))
    x_support,y_support = m.any(dim=0), n.any(dim=0)
    tiny = 1e-8
    lam = 1e-3/rank
    for _ in range(200):
        xr,yr = h[:,ids] @ w, h[:,idy] @ g
        px = (wx*x) @ w.T; qx = (wx*xr) @ w.T
        py = (wy*y) @ g.T; qy = (wy*yr) @ g.T
        numerator = torch.zeros_like(h).index_add(1,ids,px).index_add(1,idy,py)
        denominator = torch.zeros_like(h).index_add(1,ids,qx).index_add(1,idy,qy)
        h *= numerator/(denominator+lam*scale[:,None]).clamp_min(tiny)
        w *= (h[:,ids].T @ (wx*x))/(h[:,ids].T @ (wx*(h[:,ids]@w))).clamp_min(tiny)
        g *= (h[:,idy].T @ (wy*y))/(h[:,idy].T @ (wy*(h[:,idy]@g))).clamp_min(tiny)
        w *= x_support
        g *= y_support
        w, factor = _normalized_rows(w,x_support)
        h[:,ids] *= factor
        g[:rank] /= factor[:rank,None]
    target_grid = torch.arange(y.shape[1],device=dev).float()*2+180
    prototypes = []
    for row in g[:rank].detach().cpu().numpy():
        indices = find_peaks(row,distance=4)[0]
        indices = sorted(indices,key=lambda k:(-row[k],k))[:3]
        widths = peak_widths(row,indices)[0]
        entries = [[180.+2*i,max(float(row[i])*max(2,2*float(width)),1e-5),
                    min(40.,max(6.,2.*float(width))),1.] for i,width in zip(indices,widths)]
        prototypes += entries + [[180.,0.,12.,0.]]*(3-len(entries))
    meta = torch.as_tensor(np.asarray(prototypes,dtype="f"),device=dev).reshape(rank,3,4)
    # Fixed-count Gaussian prototypes replace the dense Raman atoms.
    centers = torch.nn.Parameter(meta[...,0].clone())
    log_area = torch.nn.Parameter(torch.log(meta[...,1]+1e-8))
    sigma = torch.nn.Parameter(meta[...,2].clone())
    optim = torch.optim.Adam((centers,log_area,sigma),lr=.025)
    before = float(((h[:,ids]@w-x).square()*wx).sum() + ((h[:,idy]@g-y).square()*wy).sum())
    for _ in range(100):
        opt_width = sigma.clamp(6,40)/2.354820045
        atoms = torch.exp(-.5*((target_grid-centers[...,None])/opt_width[...,None])**2)
        atoms = atoms/(2*atoms.sum(-1,keepdim=True).clamp_min(tiny))
        constrained = (log_area.exp()[...,None]*meta[...,3,None]*atoms).sum(1)
        theory = h[:,:rank]@constrained+h[:,rank+4:]@g[rank:]
        loss = ((theory-y).square()*wy).sum()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        with torch.no_grad():
            centers.clamp_(180,1428)
            sigma.clamp_(6,40)
    meta[...,0] = centers.detach()
    meta[...,1] = log_area.detach().exp()
    meta[...,2] = sigma.detach()
    return w.detach(),meta.flatten(0,1).detach(),dict(rank=rank,private_per_modality=4,
        dense_error=before, gaussian_raman_error=float(loss.detach()),
        active_atoms=int((meta[...,3].sum(1)>0).sum()))
