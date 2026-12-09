"""Measure A-line mechanisms on the predeclared real first batch."""

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.sbx_training_ops import peak_geometry, shared_grad_norms
from .a_data import Cohort, library, species_batch, swap_rows, tensor
from .a_model import active_donor_support, harmonic_windows
from .a_objectives import objective, utility_labels
from .flagship import ARMS, atom_json, build, setup_birth
from .shared import _sg_channels


def _gradient_gap(device):
    n=1
    mask=torch.tensor([[True,True,True,True,False,False,True,True,True,True,True,True,
                       True,True,True,True]],device=device)
    target=torch.zeros_like(mask,dtype=torch.float32)
    value=target.clone().requires_grad_()
    code=torch.arange(n,device=device)
    raw=peak_geometry(value,target,mask,code)
    gap=torch.where(mask,value,value+13.)
    changed=peak_geometry(gap,target,mask,code)
    with torch.no_grad():
        peak=target.clone()
        peak[0,9]=1.
    clipped=peak_geometry(value,peak,mask,code)
    grad,=torch.autograd.grad(changed.maxavg+changed.first_difference,value)
    return dict(gap_sentinel_change_l1=float((gap-value).abs().sum()),
                pool_gap_delta=float((raw.maxavg-changed.maxavg).abs()),
                diff_gap_delta=float((raw.first_difference-changed.first_difference).abs()),
                pool_valid_peak_delta=float(clipped.maxavg), diff_valid_peak_delta=float(clipped.first_difference),
                gap_gradient_maxabs=float(grad[~mask].abs().max()))


def _sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def _bench(fn, device, count=3):
    timing, peak = [],0.
    with torch.no_grad():
        fn()
        _sync(device)
        for _ in range(count):
            if device.type=="cuda":
                torch.cuda.reset_peak_memory_stats(device)
                baseline=torch.cuda.memory_allocated(device)
            t=time.perf_counter()
            fn()
            _sync(device)
            timing.append((time.perf_counter()-t)*1000)
            if device.type=="cuda":
                peak=max(peak,(torch.cuda.max_memory_allocated(device)-baseline)/2**20)
    return timing,peak


def _sparse(model,x,m,lib,allowed):
    device=x.device
    with torch.no_grad():
        ref=model.transfer["encoder"](lib.x,lib.imask)
        q,a,null,_,logits,legal,_,_=model.retrieve(x,m,lib,allowed,ref)
        dense_pairs=legal.any(1).nonzero()
        sparse=active_donor_support(a,null)
        real_point=(torch.einsum("nhk,hl->nkl",a,model.bands)*lib.mask[None])
        controlled=a*0
        for i in range(len(x)):
            eligible=legal[i].any(0).nonzero().flatten()
            if eligible.numel():
                supported=eligible[0]
                controlled[i,:,supported]=.5*legal[i,:,supported]
        given=1-controlled.sum(-1)
        controlled_support=active_donor_support(controlled,given)
    args=(x,m,None,lib,allowed)
    compare=dict(frozen=(controlled,given,legal))
    dense=model(*args,**compare,dense=True)
    packed=model(*args,**compare,dense=False)
    params=(model.transfer["encoder"].fusion.weight,model.graph.keep.weight,
            model.transfer["shift_head"].shared_z)
    d=torch.autograd.grad(dense["spectrum"].square().sum(),params,allow_unused=True)
    s=torch.autograd.grad(packed["spectrum"].square().sum(),params,allow_unused=True)
    error=max(float((x-y).abs().max()) for x,y in zip(d,s) if x is not None and y is not None)
    scale=max(float(x.abs().max()) for x in d if x is not None)
    raw_out=model.transport(q,ref,lib,real_point,sparse.pair_index)
    dense_ms,dense_mem=_bench(lambda:model.transport(q,ref,lib,real_point,dense_pairs),device)
    sparse_ms,sparse_mem=_bench(lambda:model.transport(q,ref,lib,real_point,sparse.pair_index),device)
    dense_end,_=_bench(lambda:model(*args,dense=True),device,count=1)
    sparse_end,_=_bench(lambda:model(*args,dense=False),device,count=1)
    # Dense vs packed is checked on identical frozen weights; score-tiling uses a separate probe.
    zoom=max(float((dense["spectrum"]-packed["spectrum"]).abs().max()),0.)
    return dict(real_active_pairs=len(sparse.pair_index),real_graph_evaluated_pairs=len(raw_out["pairs"]),
                dense_pairs=len(dense_pairs),controlled_active_pairs=len(controlled_support.pair_index),
                controlled_graph_evaluated_pairs=len(packed["pairs"]),dense_sparse_max_abs=zoom,
                dense_sparse_grad_max_abs=error,reference_grad_max_abs=scale,
                dense_ms=dense_ms,sparse_ms=sparse_ms,dense_mem_mib=dense_mem,sparse_mem_mib=sparse_mem,
                end_to_end_dense_ms=dense_end[0],end_to_end_sparse_ms=sparse_end[0],
                timing_backend="cuda_synchronize" if device.type=="cuda" else "cpu_monotonic",
                preliminary_entropy_mean=float((-a*a.clamp_min(1e-8).log()).sum(-1).mean()))


def _actual_score_tile_probe(model,x,m,lib,allowed):
    old=model.score_chunk
    params=(model.transfer["encoder"].fusion.weight, model.util[0].weight)
    def run_out(size):
        model.score_chunk=size
        out=model(x,m,None,lib,allowed)
        loss=(out["spectrum"].square().mean()+out["weights"].square().mean())
        return out,torch.autograd.grad(loss,params,allow_unused=True)
    try:
        baseline,base_grad=run_out(len(lib.indices))
        tiled,tile_grad=run_out(24)
    finally:
        model.score_chunk=old
    get_diff=lambda k:float((baseline[k]-tiled[k]).abs().max())
    max_gradient=max(float((a-b).abs().max()) for a,b in zip(base_grad,tile_grad) if a is not None and b is not None)
    return dict(weight_max_abs=get_diff("weights"), final_spectrum_max_abs=get_diff("spectrum"),
                gradient_max_abs=max_gradient)


def _shift(model, x, m, lib, allowed, wrong):
    probe=copy.deepcopy(model)
    probe.eval()
    with torch.no_grad():
        original=probe(x,m,None,lib,allowed)
        before=original["shift"].abs().max()
        fixed=(original["weights"],original["null"],original["legal"])
        probe.transfer["shift_head"].readout[-1].weight.fill_(.1)
        ref=probe(x,m,None,lib,allowed,frozen=fixed)
        altered=probe(wrong,m,None,lib,allowed,frozen=fixed)
        live=lib.peaks[ref["pairs"][:,1]]
        if not torch.equal(ref["pairs"],altered["pairs"]) or not live.any():
            raise ValueError("Shift-mode probe needs shared valid query-donor peaks")
        vary = torch.where(live,ref["shift"],0.)
        counts=live.sum(1)
        means=(vary.sum(1)/counts.clamp_min(1))[:,None]
        peak_vary=float(torch.where(live,(vary-means).abs(),0.).max())
        delta=float((ref["kernel"]-altered["kernel"]).abs().max())
        valid= (delta<=1e-7 if model.mode=="shared" else delta>1e-7 and peak_vary>1e-7)
        if float(before)>1e-7 or not valid:
            raise ValueError(f"Actual {model.arm}/{model.mode} shift failed the controlled query and peak probes")
        return dict(mode=model.mode,initial_shift_max_abs=float(before),kernel_change_max_abs=delta,
                    per_peak_shift_change=peak_vary,active_peaks=int(live.sum()),
                    within_shift_range=bool((ref["shift"].abs()<=8).all()))


def _birth(model,data,ix,lib,metadata):
    x,m=tensor(data.ir[ix],lib.y.device),tensor(data.ir_mask[ix],lib.y.device)
    b=tensor(data.b[ix],lib.y.device)
    allowed=data.utility_input(ix,lib)
    model.adapt.requires_grad_(False)
    model.birth_gate.requires_grad_(True)
    predict=model(x,m,b,lib,allowed)
    with torch.no_grad():
        verify_before=float(model.birth_gate)
    birth_mass=2*predict["birth_parts"].sum()
    # Area derivative through the learned event head, before thresholding.
    saliency,=torch.autograd.grad(birth_mass,model.birth_head[-1].bias,retain_graph=True)
    y=tensor(data.raman[ix],lib.y.device)
    observed=tensor(data.mask[ix],lib.y.device)
    loss=(((predict["spectrum"]-y).square()*observed).sum(1)/observed.sum(1)).mean()
    loss=loss+.005*(model.birth_gate-1).square()
    opt=torch.optim.Adam([model.birth_gate],lr=.01)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gate_grad=float(model.birth_gate.grad)
    opt.step()
    model.birth_gate.detach().clamp_(.2,1.5)
    return dict(gate_before=verify_before,gate_after=float(model.birth_gate.detach()),gate_grad=gate_grad,
                emitted_birth_area=float(birth_mass.detach()),positive_area_gradient_norm=float(saliency.norm()),
                band_swap_ir_change_l1=metadata["swap_changed_l1"],frozen_context_max_abs=metadata["context_diff"],
                mask_changed_points=0,swap_overlap_points=metadata["swap_overlap"])


def run_smoke(args):
    config=args.config
    seed=args.seed
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    device=torch.device(getattr(args,"device",None) or "cuda:0")
    data=Cohort(args.bundle,seed)
    train,halves=data.fold(0)
    batch=next(species_batch(data,train,seed+10029))
    lib=library(data,train,device)
    x,m=tensor(data.ir[batch],device),tensor(data.ir_mask[batch],device)
    allowed=data.utility_input(batch,lib)
    utility,_=utility_labels(data,train,lib,config["raman_band_edges"])
    labels=utility[np.searchsorted(train,batch)]
    sparse={}
    norms={}
    gradient_support={}
    swaps={}
    wiring={}
    births=dict(gate_bounds=[.2,1.5],shrink_target=1.,shrink_weight=.005)
    previous_shapes={}
    detached=[]
    for arm in ARMS:
        model=build(arm,None,config,device,seed)
        setup_birth(model,data,train,seed)
        terms,output,info=objective(model,data,batch,lib,None,labels,config,drop=True,phase="joint")
        measured,ratios=shared_grad_norms(terms,model.transfer["encoder"].parameters())
        wrong,=torch.autograd.grad(terms["swap"],output["wrong"],retain_graph=True,allow_unused=True)
        detached.append(float(wrong.norm()) if wrong is not None else 0.)
        info["context_diff"]=float((output["weights"]-output["wrong_weights"]).abs().max())
        norms[arm]=measured
        gradient_support[arm]=dict(ratios=ratios,losses={k:float(v.detach()) for k,v in terms.items()},**info)
        atom_json(out/f"{arm}_first_batch_gradients.json",gradient_support[arm])
        print("A first-batch {} {}".format(arm,json.dumps(gradient_support[arm],allow_nan=False)),flush=True)
        model.eval()
        if arm!="F1":
            sparse[arm]=_sparse(model,x,m,lib,allowed)
            sparse[arm]["chunked_scores"]=_actual_score_tile_probe(model,x,m,lib,allowed)
        wiring[arm]=_shift(model,x,m,lib,allowed,output["swapped_input"])
        if arm=="F3":
            existing=model.mode
            model.mode="shared"
            wiring["F3_shared_kernel"]=_shift(model,x,m,lib,allowed,output["swapped_input"])
            model.mode=existing
        if arm in ("F3","F4"):
            births[arm]=_birth(model,data,halves[1],lib,info)
        if arm=="F4":
            encoder=model.transfer["encoder"]
            with torch.no_grad():
                original=encoder(x,m)
                high=model.transfer["encoder"](x+(.65* (encoder.axis[None]>=1600))*m,m)
                low=encoder.centers_cm<1428
                test_mask=m.clone()
                test_mask[:,90:93]=False
                test_mask[:,-130:]=False
                gap=encoder(x,test_mask)
                sentinel=encoder(x+99*(~test_mask),test_mask)
                empty=encoder(x,torch.zeros_like(m))
                curve,leg=harmonic_windows(x,m,model.grid)
                changed=m & (encoder.axis[None]<1600)
                masked,after=harmonic_windows(x,changed,model.grid)
                with torch.no_grad():
                    audit=model(x,m,None,lib,allowed)
                allowed_high=audit["high"][:,2][~audit["blind"]]
                sg=_sg_channels(x,test_mask)
                sg_sentinel=_sg_channels(x+99*~test_mask,test_mask)
            previous_shapes=dict(tokens_shape=list(original.tokens.shape),layers=1,heads=4,ffn_dim=64,pre_ln=True,
                                 global_token_response=float((original.tokens[:,low]-high.tokens[:,low]).abs().max()),
                                 padded_token_leak=max(float((gap.tokens-sentinel.tokens).abs().max()),
                                             float(empty.tokens.abs().max()),float(gap.tokens[~gap.valid].abs().max())))
            wiring["harmonic"] = dict(legal_windows=int(leg.sum()),after_mask_legal_windows=int(after.sum()),
                              bias_change_after_mask=float((curve-masked).abs().sum()),
                              below_374_windows=int(leg[...,model.grid<374].sum()))
            wiring["high_frequency_mean"] = dict(confident_points=int((~audit["blind"]).sum()),
                        confident_mean_weight_max=float(allowed_high.abs().max()) if allowed_high.numel() else 0.,
                        lowest_mean_low_frequency_weight=float(audit["low"][:,2].min()))
            wiring["sg_and_dropout"] = dict(sg_mask_sentinel_maxabs=float((sg-sg_sentinel).abs().max()),
                                  trained_dropout_counts={k:v["drop_count"] for k,v in gradient_support.items()},
                                  eval_dropout_count=audit["drop_count"],
                                  conditional_shift_from_query_and_peak=True)
        del model,output,terms
    weighted = dict(parameter_names=[name for name,_ in encoder.named_parameters()],norm_scope="shared_encoder",
                    precision="fp32_preclip_weighted",weighted_norms=norms,strides=[2,4,8],pool_weight=.10,
                    diff_weight=.05,swap_weight=.15,swap_margin=.05,nce_weight=.05,
                    detached_wrong_gradient_norm=max(detached),support=gradient_support,**_gradient_gap(device))
    return dict(batch_ids=data.ids[batch].tolist(),weighted_gradients_geometry=weighted,
                attention_sparse_graph={**previous_shapes,"by_arm":sparse},
                birth_query_swap=births,flagship_wiring=wiring)
