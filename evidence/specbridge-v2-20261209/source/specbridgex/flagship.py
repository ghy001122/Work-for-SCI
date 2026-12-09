"""Train and evaluate the four SpecBridge-X flagships and their mechanism variants."""

import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from scripts.sbx_budget import GRID, POINTS, calibrate_half, freeze_fold, read_frozen
from scripts.sbx_training_ops import lmm_pairs, peak_geometry, shared_grad_norms
from .a_data import Cohort, fit_provenance, library, measured_peaks, random_groups, species_batch, swap_rows, tensor
from .a_dictionary import dictionary
from .a_model import Bridge
from .a_objectives import objective, nearest_ir, utility_labels
from .a_release import fit_static, release_arms, write_events


ARMS = ("F1","F2","F3","F4")
VARIANTS = ("shared_kernel","birth_off","free_residual","nmf24")


def atom_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".npz.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp,path)


def atom_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
    os.replace(tmp,path)


def atom_torch(path, state):
    temp = path.with_suffix(".pth.tmp")
    torch.save(state,temp)
    os.replace(temp,path)


def compute_static(data, fold, seed=2026):
    """A single outer-fold calibration definition used by A and all controls."""
    train,_ = data.fold(fold)
    ro = np.zeros((len(data.ids),len(data.axis)),dtype="f")
    groups = random_groups(data,train,seed+1009*fold)
    for queries in groups:
        fit = np.setdiff1d(train,queries,assume_unique=True)
        lib = library(data,fit,torch.device("cpu"))
        dist, valid = nearest_ir(data,queries,lib.indices)
        distances = np.where(valid,dist,np.inf)
        pick = np.argmin(distances,axis=1)
        support = data.mask[lib.indices[pick]] & valid.any(1)[:,None]
        mean = lib.mean.numpy()
        ro[queries] = np.where(support,.5*(data.raman[lib.indices[pick]]+mean),mean)
    return fit_static(ro[train],data.raman[train],data.mask[train])


def build(arm,variant,config,device,seed):
    torch.manual_seed(seed)
    return Bridge(arm,variant,config).to(device)


def setup_birth(model,data,rows,seed):
    if model.birth == "none":
        return {}
    device = model.grid.device
    h = [p for i in rows for p in measured_peaks(data.raman[i],data.mask[i])]
    if h:
        area = np.median([2*p[1]*p[2] for p in h])
        model.training_area.fill_(float(max(.01,area)))
        slots = (24 if model.variant=="nmf24" else 16)*3 if model.birth=="coupled_nmf" else 156
        probability = np.clip(len(h)/len(rows)/slots,.05,.25)
        model.birth_logit.fill_(float(np.log(probability/(1-probability))))
    if model.birth != "coupled_nmf":
        return dict(anchor_slots=156,positive_area_median=float(model.training_area))
    rank = 24 if model.variant=="nmf24" else 16
    args = [tensor(v[rows],device) for v in (data.ir,data.ir_mask,data.raman,data.mask,data.codes)]
    model.dictionary_ir,model.dictionary_meta,details = dictionary(*args,rank,seed)
    return details


def infer(model,data,rows,lib,*,bypass_b=False,reference=None,frozen=None,swap=None,
          disable_birth=False):
    device = lib.y.device
    x = data.ir[rows] if swap is None else swap
    return model(tensor(x,device),tensor(data.ir_mask[rows],device),
                 None if bypass_b else tensor(data.b[rows],device),
                 lib,data.utility_input(rows,lib),reference=reference,frozen=frozen,
                 disable_birth=disable_birth)


def _train(model,data,rows,lib,steps,config,seed,phase,*,draft=None,labels=None,
           monitor=None,enable_mixup=False,validate_grad=False):
    selection = species_batch(data,rows,seed+29 + (10000 if phase=="joint" else 0))
    position = {source:i for i,source in enumerate(rows)}
    if labels is None:
        labels, utility = utility_labels(data,rows,lib,config["raman_band_edges"])
    else:
        utility = {}
    opts = config["train"]
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=opts["learning_rate"],
                              weight_decay=opts["weight_decay"])
    rng = np.random.default_rng(seed+357)
    gen = torch.Generator(device=lib.y.device).manual_seed(seed+709)
    norm_trace = {}
    losses, visible = [], dict(drop_count=0,eligible_swap=0,hinge_active=0,valid_negatives=0)
    visit = {str(data.ids[i]):0 for i in rows}
    model.train()
    start = time.monotonic()
    for step in range(steps):
        idx = next(selection)
        inner = np.asarray([position[i] for i in idx])
        terms, output, meta = objective(model,data,idx,lib,None,labels[inner],config,
                                         draft=None if draft is None else draft[idx],
                                         drop=phase=="joint",phase=phase,gen=gen)
        loss = sum(terms.values())
        if phase=="joint" and enable_mixup:
            device = lib.y.device
            edges = np.column_stack((np.arange(len(idx)),np.roll(np.arange(len(idx)),1)))
            mixed = lmm_pairs(*(tensor(z[idx],device) for z in (data.ir,data.raman,data.ir_mask,data.mask)),
                              pairs=edges,compatible=np.ones(len(edges),dtype=bool),arm=model.arm,
                              stage="train66",enabled=True,rng=rng)
            if mixed is not None:
                x,y,m,n,_,p = mixed
                allowed = data.utility_input(idx,lib)
                allowed = allowed[p[:,0]] & allowed[p[:,1]]
                forecast = model(x,m,None,lib,allowed)["spectrum"]
                geom = peak_geometry(forecast,y,n,torch.arange(len(x),device=device))
                loss = loss + (((forecast-y).square()*n).sum(1)/n.sum(1).clamp_min(1)).mean()
                loss = loss + .1*geom.maxavg + .05*geom.first_difference
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {model.arm} {phase} loss at step {step}")
        if phase=="joint" and step==0:
            norms, ratios = shared_grad_norms(terms,model.transfer["encoder"].parameters())
            norm_trace = dict(norms=norms,ratios=ratios,sample_id=data.ids[idx].tolist(),**meta)
            if monitor is not None:
                atom_json(monitor,norm_trace)
            threshold = config["gradient_smoke"]
            if validate_grad and (ratios["swap"]<threshold["min_swap_ratio"] or
                                  ratios["nce"]<threshold["min_nce_ratio"]):
                raise ValueError(f"{model.arm} first joint gradients below locked gates: {ratios}")
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
        losses.append(float(loss.detach()))
        for i in idx:
            visit[str(data.ids[i])]+=1
        for k in visible:
            visible[k]+=meta[k]
    return dict(phase=phase,seed=seed,updates=steps,loss=losses,visited_queries=visit,utility=utility,
                first_joint=norm_trace,seconds=time.monotonic()-start,**visible)


def _nested(model_name,variant,config,data,train,device,seed,out):
    result = np.zeros_like(data.raman)
    seen, details = [], []
    groups = random_groups(data,train,seed)
    for k, held in enumerate(groups):
        fit = np.setdiff1d(train,held,assume_unique=True)
        lib = library(data,fit,device)
        group_seed = seed+71+113*k
        student = build(model_name,variant,config,device,group_seed)
        state = _train(student,data,fit,lib,int(config["train"]["editor_steps"]),config,group_seed,"editor")
        student.eval()
        with torch.no_grad():
            result[held] = infer(student,data,held,lib,bypass_b=True,disable_birth=True)["base"].cpu().numpy()
        seen.extend(held.tolist())
        details.append(dict(group=k,fit=data.ids[fit].tolist(),held=data.ids[held].tolist(),
                            fit_species=sorted(set(data.species[fit])),**state))
        atom_npz(out/f"group{k}.npz",sample_id=data.ids[held],species=data.species[held],pred=result[held])
        atom_json(out/f"group{k}.json",details[-1])
    if sorted(seen) != train.tolist():
        raise ValueError("Nested held-out predictions do not cover the 66 training species exactly once")
    return result, details


def _m3_prior(model,prep,extra,y,mask,steps=120):
    b,_,mean = prep["stacked"].unbind(1)
    mass = extra["preedit_mass"]
    donor = extra["preedit"]/mass.clamp_min(1e-7)
    source = torch.stack((b,donor,mean),1)
    availability = torch.stack((torch.ones_like(mass),mass.gt(0),torch.ones_like(mass)),1)
    logit = torch.zeros(3,device=y.device,requires_grad=True)
    opt = torch.optim.Adam([logit],lr=.08)
    for _ in range(steps):
        weights = logit.softmax(-1)[None,:,None]*availability
        weights = weights/weights.sum(1,keepdim=True).clamp_min(1e-8)
        mix=(weights*source).sum(1)
        loss = (((mix-y).square()*mask).sum(1)/mask.sum(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return logit.softmax(-1).detach()


def _fit_adapt(model,data,ix,lib,config):
    device = lib.y.device
    for p in model.parameters():
        p.requires_grad_(False)
    model.adapt.requires_grad_(True)
    model.birth_gate.requires_grad_(model.birth!="none")
    model.eval()
    with torch.no_grad():
        model.adapt.zero_()
        model.birth_gate.fill_(1.)
        prep, extra = model(tensor(data.ir[ix],device),tensor(data.ir_mask[ix],device),tensor(data.b[ix],device),
                            lib,data.utility_input(ix,lib),prepare_only=True)
    y,n = tensor(data.raman[ix],device),tensor(data.mask[ix],device)
    prior = _m3_prior(model,prep,extra,y,n)
    opt = torch.optim.Adam([p for p in (model.adapt,model.birth_gate) if p.requires_grad],
                           lr=config["train"]["adapt_lr"])
    gate_history = []
    first = {}
    for step in range(config["train"]["adapt_steps"]):
        out = model.render_context(prep,extra)
        yhat = out["spectrum"]
        loss = (((yhat-y).square()*n).sum(1)/n.sum(1).clamp_min(1)).mean()
        loss = loss+config["loss"]["route_shrink"]*(out["band"] - prior).square().mean()
        if model.birth != "none":
            loss = loss+config["birth_adapt"]["shrink_weight"]*(model.birth_gate-1).square()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step==0:
            first = dict(gate_before=float(model.birth_gate.detach()),gate_grad=float(model.birth_gate.grad)
                         if model.birth_gate.grad is not None else 0.,
                         active_fraction=float((out["birth_probability"]>0).float().mean())
                         if out["birth_probability"].numel() else 0.)
        opt.step()
        if model.birth != "none":
            with torch.no_grad():
                model.birth_gate.clamp_(*config["birth_adapt"]["bounds"])
        gate_history.append(float(model.birth_gate.detach()))
    return dict(sample_id=data.ids[ix].tolist(),fit_species=sorted(set(data.species[ix])),
                updates=config["train"]["adapt_steps"],m3_prior=prior.cpu().tolist(),gate=gate_history,**first)


def context_arrays(data, rows, lib, prediction):
    a = prediction["weights"].detach().cpu().numpy()
    mass = prediction["preedit_mass"].detach().cpu().numpy()
    weighted = prediction["preedit"].detach().cpu().numpy()
    k = np.argmax(a.sum(1),axis=-1)
    live = a.sum((1,2))>0
    y, obs = lib.y.detach().cpu().numpy(), lib.mask.cpu().numpy()
    return dict(**data.point_meta(rows), b=data.b[rows],
                mean=np.broadcast_to(lib.mean.cpu().numpy(),(len(rows),len(data.axis))),
                preedit=np.divide(weighted,mass,out=np.zeros_like(weighted),where=mass>0),
                preedit_mask=mass>0,preedit_weighted=weighted,preedit_mass=mass,
                top1=np.where(live[:,None],y[k],0.),top1_mask=live[:,None]&obs[k],
                top1_id=np.where(live,data.ids[lib.indices[k]],""),
                donor_id=data.ids[lib.indices],donor_weights=a,donor_null=prediction["null"].detach().cpu().numpy())


def _combined(parts, order):
    common = {"donor_id","raman_axis"}
    result = {}
    for key,value in parts[0].items():
        if key in common:
            if not all(np.array_equal(value,b[key]) for b in parts[1:]):
                raise ValueError(f"Context provenance changed: {key}")
            result[key] = value
        else:
            result[key]=np.concatenate([part[key] for part in parts],axis=0)[order]
    return result


def _calibrate(model,data,halves,lib,beta,config,fold,seed,out):
    traces, scores = [], []
    for score_half, scoring in enumerate(halves):
        rows=halves[1-score_half]
        groups = random_groups(data,rows,seed+203+score_half)
        by_group = []
        release = []
        ids = []
        for k,held in enumerate(groups):
            fit=np.setdiff1d(rows,held,assume_unique=True)
            trace = _fit_adapt(model,data,fit,lib,config)
            with torch.inference_mode():
                correct = infer(model,data,held,lib)
                rendered,_ = release_arms(correct,beta,GRID)
                context = context_arrays(data,held,lib,correct)
            ids.extend(held.tolist())
            release.append(rendered)
            provenance = fit_provenance(data,fit)
            context.update(crossfit_group=np.full(len(held),k),fit_species_json=np.full(len(held),provenance))
            by_group.append(context)
            traces.append(dict(score_half=score_half,adapt_group=k,test=data.ids[held].tolist(),**trace))
        order=np.argsort(ids)
        merged=_combined(by_group,order)
        row_order=np.asarray(ids)[order]
        pred=np.concatenate(release,axis=1)[:,order]
        cal=out/"calibration"
        atom_npz(cal/f"context_half{score_half}.npz",**merged)
        path=cal/f"score_half{score_half}.npz"
        keys=("sample_id","species","fold","raman_axis","crossfit_group","fit_species_json")
        atom_npz(path,**{key:merged[key] for key in keys},pred=pred,raman=data.raman[row_order],
                 raman_mask=data.mask[row_order],thresholds=np.asarray(GRID))
        scores.append(calibrate_half(path,data.assignments,fold,score_half,data.score_fn()))
    freeze_fold(out/"thresholds.csv",scores)
    return traces


def _score(model,data,halves,lib,beta,config,out,traces):
    points = read_frozen(out/"thresholds.csv")
    samples,contexts,events,swaps = [],[],[],[]
    released = {(p,mode):[] for p in POINTS for mode in ("correct","query_swap")}
    offs = {p:[] for p in POINTS}
    threshold_values = {p:[] for p in POINTS}
    for half, scoring in enumerate(halves):
        fit = halves[1-half]
        trace = _fit_adapt(model,data,fit,lib,config)
        traces.append(dict(adapt_group="final",score_half=half,**trace))
        samples.extend(scoring.tolist())
        swap,which,common=swap_rows(data.ir[scoring],data.ir_mask[scoring],data.species[scoring])
        swaps.append(data.ids[scoring[which]])
        with torch.inference_mode():
            good = infer(model,data,scoring,lib)
            fixed = (good["weights"],good["null"],good["legal"])
            bad = infer(model,data,scoring,lib,frozen=fixed,swap=swap)
            if not torch.equal(good["weights"],bad["weights"]):
                raise ValueError("Counterfactual changed frozen donor weights")
            contexts.append(context_arrays(data,scoring,lib,good))
            release_grid = [points[(half,p)] for p in POINTS]
            prediction, gt = release_arms(good,beta,release_grid,log_events=True)
            swapped, bt = release_arms(bad,beta,release_grid,log_events=True)
            events.extend([dict(correct=x,query_swap=y,shared_visible_points=int(m.sum()),source=str(s))
                           for x,y,m,s in zip(gt,bt,common,swaps[-1])])
            for k,p in enumerate(POINTS):
                released[(p,"correct")].append(prediction[k])
                released[(p,"query_swap")].append(swapped[k])
                cutoff = float("inf") if release_grid[k]=="ALL_OFF" else release_grid[k]
                threshold_values[p].append(np.full(len(scoring),cutoff))
            if model.birth!="none":
                no_birth = infer(model,data,scoring,lib,frozen=fixed,disable_birth=True)
                preds,_ = release_arms(no_birth,beta,release_grid)
                for k,p in enumerate(POINTS):
                    offs[p].append(preds[k])
        atom_torch(out/f"adapt_half{half}.pth",dict(transfer=model.transfer.state_dict(),
                     route=model.adapt.detach().cpu(),birth_gate=model.birth_gate.detach().cpu(),
                     mode=model.mode,fit_species=trace["fit_species"]))
    order=np.argsort(samples)
    ix=np.asarray(samples)[order]
    metadata=data.point_meta(ix)
    context=_combined(contexts,order)
    atom_npz(out/"context.npz",**context)
    write_events(out/"events.jsonl",data.ids[ix],[events[i] for i in order])
    for (p,mode),pred in released.items():
        values=np.concatenate(pred)[order]
        if values.shape!=(40,625) or not np.all(np.isfinite(values)):
            raise ValueError("Failed to produce all finite frozen spectra")
        atom_npz(out/p/f"{mode}.npz",**metadata,pred=values,missing_fraction=0.,operating_point=p,
                 applied_threshold=np.concatenate(threshold_values[p])[order],seed=2026,
                 swap_source_id=np.concatenate(swaps)[order] if mode=="query_swap" else data.ids[ix])
    for p,pred in offs.items():
        if pred:
            atom_npz(out/p/"same_weights_birth_off.npz",**metadata,pred=np.concatenate(pred)[order],
                     missing_fraction=0.,operating_point=p,
                     applied_threshold=np.concatenate(threshold_values[p])[order])


def run(args):
    arm,variant,fold,config = args.arm, args.variant, args.fold, args.config
    if arm not in ARMS or (variant and (arm!="F3" or variant not in VARIANTS)) or fold not in range(4):
        raise ValueError("A-line needs one named arm, outer fold, and its optional F3 variant")
    data = Cohort(args.bundle,args.seed)
    train,halves = data.fold(fold)
    device = torch.device("cuda:0")
    seed=args.seed+1009*fold
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    model=build(arm,variant,config,device,seed)
    beta=compute_static(data,fold,args.seed)
    np.save(out/"static_event_beta.npy",beta)
    lib=library(data,train,device)
    train_trace=[]
    complete=out/"shared_model.pth"
    if complete.is_file():
        ckpt=torch.load(complete,map_location=device,weights_only=True)
        if (ckpt["arm"],ckpt["variant"],ckpt["fold"],ckpt["seed"],ckpt["fit_ids"]) != (
                arm,variant,fold,args.seed,data.ids[train].tolist()):
            raise ValueError("Saved shared state has different experiment provenance")
        for attr in ("dictionary_ir","dictionary_meta"):
            setattr(model,attr,ckpt["state"][attr])
        model.load_state_dict(ckpt["state"],strict=True)
        train_trace=ckpt["fit_trace"]
    else:
        nested,provenance=_nested(arm,variant,config,data,train,device,seed,out/"train66_crossfit")
        model=build(arm,variant,config,device,seed)
        births=setup_birth(model,data,train,seed)
        labels,receipt=utility_labels(data,train,lib,config["raman_band_edges"])
        train_trace.extend(provenance)
        train_trace.append(_train(model,data,train,lib,int(config["train"]["editor_steps"]),
                                  config,seed,"editor",labels=labels))
        train_trace.append(_train(model,data,train,lib,int(config["train"]["joint_steps"]),
                                  config,seed,"joint",draft=nested,labels=labels,
                                  monitor=out/"first_joint_gradients.json",validate_grad=True,
                                  enable_mixup=bool(args.lmm_mixup and arm in ("F3","F4"))))
        train_trace.append(dict(utility_supervision=receipt,dictionary=births))
        atom_torch(complete,dict(arm=arm,variant=variant,fold=fold,seed=args.seed,mode=model.mode,
                   fit_ids=data.ids[train].tolist(),fit_trace=json.loads(json.dumps(train_trace)),state=model.state_dict(),
                   transfer=model.transfer.state_dict()))
    traces=_calibrate(model,data,halves,lib,beta,config,fold,seed,out)
    _score(model,data,halves,lib,beta,config,out,traces)
    atom_json(out/"run.json",dict(arm=arm,variant=variant,fold=fold,seed=args.seed,shift_mode=model.mode,
                fit_ids=data.ids[train].tolist(),fit_species=sorted(set(data.species[train])),
                final_predictions=40,weights=complete.name,lmm_mixup=bool(args.lmm_mixup),
                seconds=time.monotonic()-start,train=train_trace,adaptation=traces,
                peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    atom_json(out/"TRAIN_OK",dict(fold=fold,arm=arm,mode=model.mode,points=list(POINTS)))
    atom_json(out/"EVALUATED",dict(fold=fold,arm=arm,mode=model.mode,points=list(POINTS)))


def smoke(args):
    from .a_smoke import run_smoke
    return run_smoke(args)
