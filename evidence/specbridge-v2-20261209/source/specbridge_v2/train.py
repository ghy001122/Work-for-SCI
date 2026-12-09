"""Train and export registered V2 components on one fold; scoring is a separate process."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from specbridgex.a_data import random_groups, swap_rows
from specbridgex.a_dictionary import dictionary
from .data import Cohort, Donors
from .model import Editor
from .training import as_tensors, learn_ranker, targets, train_steps


def plain(obj):
    if isinstance(obj,(np.integer,np.floating)):
        return obj.item()
    if isinstance(obj,np.ndarray):
        return obj.tolist()
    if isinstance(obj,Path):
        return str(obj)
    raise TypeError(type(obj).__name__)


def put_json(path,value):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value,default=plain,indent=2),encoding="utf8")
    os.replace(tmp,path)


def put_npz(path,arrays):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    os.replace(tmp,path)


def put_torch(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp")
    torch.save(value,tmp)
    os.replace(tmp,path)


def join_parts(parts,perm=None):
    res={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return res if perm is None else {k:v[perm] for k,v in res.items()}


class Predictor:
    def __init__(self,data,state,device="cpu"):
        self.data,self.state,self.device=data,state,device
        self.model=Editor(state["birth"]).to(device)
        self.model.ablation=state.get("ablation")
        self.model.load_state_dict(state["model"],strict=True)
        self.model.eval()
        self.bank=Donors(data,state["fit_rows"],state["donor_method"],state.get("ranker"))

    def prepare(self,indices,query_ir=None,query_mask=None):
        return self.bank.prepare(indices,self.state["amplitude"],query_ir,query_mask)

    def predict(self,indices,query_ir=None,query_mask=None,frozen=None,edit="full",fusion=.05,birth=True,
                amplitude_frozen=True,b_values=None,fill=True,freeze_attention=False):
        raw=self.bank.prepare(indices,self.state["amplitude"],query_ir,query_mask,fixed=frozen,
                              amplitude_frozen=amplitude_frozen) if frozen is not None else self.prepare(indices,query_ir,query_mask)
        q=as_tensors(raw,self.device)
        if fusion and b_values is None:
            if not np.all(self.data.folds[indices]==self.state["fold"]):
                raise ValueError("Frozen B requested on its in-fold training species")
            b_values=self.data.b[indices]
        b=None if b_values is None else torch.as_tensor(b_values,dtype=torch.float,device=self.device)
        weights=None
        if frozen is not None and freeze_attention:
            with torch.no_grad():
                _,weights=self.model.peak_context(as_tensors(frozen,self.device))
        return self.model(q,edit=edit,fusion=fusion,b=b,enable_birth=birth,fill=fill,frozen_attention=weights)


def load_predictor(bundle,checkpoint,device="cpu"):
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    return Predictor(Cohort(bundle,state["seed"]),state,device)


def scopes(data,train,seed):
    """Outer 66 + each inner fit + three lawful calibration subfits per inner group."""
    groups=random_groups(data,train,seed)
    for j,test in enumerate(groups):
        fit=np.setdiff1d(train,test)
        yield f"inner_{j}",fit,test
        for c,cal in enumerate(random_groups(data,fit,seed+31+j)):
            yield f"inner_{j}/calibration/split_{c}",np.setdiff1d(fit,cal),cal


def nested_pairs(data,rows,n,fold):
    """One nested fixed sequence; exhaust first specimens before second specimens."""
    if n not in (14,40,80,120):
        raise ValueError("Unregistered paired-data size")
    rng=np.random.default_rng(2026+fold)
    species=rng.permutation(np.unique(data.species[rows]))
    ordered=[rng.permutation(rows[data.species[rows]==name]) for name in species]
    sequence=[group[j] for j in range(max(map(len,ordered))) for group in ordered if j<len(group)]
    return np.sort(sequence[:n])


def crossfit_inputs(data,rows,method,seed):
    parts,order=[],[]
    for held in random_groups(data,rows,seed):
        fit=np.setdiff1d(rows,held)
        if not len(held) or not len(fit):
            raise ValueError("Too few species for training-side crossfit")
        ranker=learn_ranker(data,fit) if method=="S4" else None
        bank=Donors(data,fit,method,ranker)
        scale=bank.fit_scale()
        parts.append(bank.prepare(held,scale))
        order.extend(held)
    order=np.asarray(order)
    return join_parts(parts,[int(np.flatnonzero(order==i)[0]) for i in rows])


def _plain_spectrum(model,raw,device):
    chunks=[]
    with torch.no_grad():
        for begin in range(0,len(raw["x"]),12):
            q=as_tensors({k:v[begin:begin+12] for k,v in raw.items()},device)
            out=model(q,enable_birth=False)
            chunks.append((out["base"]+out["donor_parts"].sum(1)).cpu().numpy())
    return np.concatenate(chunks)


def birth_wiring(model,raw,device):
    """Perturb only event probability and fitted width on a disposable control copy."""
    import copy
    m=copy.deepcopy(model).eval()
    q=as_tensors({key:value[:2] for key,value in raw.items()},device)
    with torch.no_grad():
        # Local edited donor intensity is an input to both readouts. Across full
        # CUDA forwards its scatter reductions can differ by a float32 ULP.
        # Hold the actual readout features fixed for the single-logit intervention.
        captured=[]
        def remember_input(module,inputs):
            captured.append(inputs[0].detach().clone())
        capture=m.birth_head.register_forward_pre_hook(remember_input)
        try:
            first=m(q)
        finally:
            capture.remove()
        repeat=m(q)
        bias=m.birth_head[-1].bias
        saved_bias=bias.detach().clone()
        bias[0]+=1.
        independent_change=m(q)
        fixed=m.birth_head.register_forward_pre_hook(lambda module,inputs:(captured[0],))
        try:
            probability_changed=m(q)
        finally:
            fixed.remove()
            bias.copy_(saved_bias)
        repeat_noise=float((first["birth_parts"]-repeat["birth_parts"]).abs().max())
        independent_difference=float((first["birth_parts"]-independent_change["birth_parts"]).abs().max())
        pdiff=float((first["birth_prob"]-probability_changed["birth_prob"]).abs().max())
        hdiff=float((first["birth_parts"]-probability_changed["birth_parts"]).abs().max())
        active=first["birth_valid"]
        peak_error=float((first["birth_parts"].amax(2)-first["birth_height"])[active].abs().max())
        j=int(torch.nonzero(m.atoms[:,3]>0,as_tuple=False)[0,0])
        m.atoms[j,2]=8. if float(m.atoms[j,2])>10. else 20.
        wide=m(q)
        pa=first["birth_parts"][:,j]/first["birth_height"][:,j,None].clamp_min(1e-8)
        pb=wide["birth_parts"][:,j]/wide["birth_height"][:,j,None].clamp_min(1e-8)
        wdiff=float((pa-pb).abs().max())
        code=m.activations(q["x"],q["m"])
        eta=float(m.step_logit.sigmoid()/(m.lipschitz+1e-7))
        bound=float(1/(m.lipschitz+1e-7))
        if not (pdiff>0 and hdiff==0 and peak_error<2e-6 and wdiff>0 and torch.isfinite(code).all()
                and code.min()>=0 and 0<eta<=bound):
            raise ValueError(f"Birth wiring failed on {device}/{m.birth}: probability change={pdiff!r}, "
                             f"conditional parts change={hdiff!r}, conditional height error={peak_error!r}, "
                             f"normalized width change={wdiff!r}, finite code={bool(torch.isfinite(code).all())}, "
                             f"code range=({float(code.min())!r}, {float(code.max())!r}), "
                             f"step={eta!r}, upper bound={bound!r}, active atom={j}, "
                             f"independent repeats={repeat_noise!r}/{independent_difference!r}")
    return dict(probability_perturbation=pdiff,max_height_render_difference=hdiff,isolated_height_error=peak_error,
                input_to_probability_intervention="same captured full-forward readout features",
                independent_repeat_max_abs=repeat_noise,independent_perturbation_max_abs=independent_difference,
                normalized_shape_width_difference=wdiff,latent_min=float(code.min()),latent_max=float(code.max()),
                lista_eta=eta if m.birth=="lista" else None,lista_spectral_bound=bound if m.birth=="lista" else None,
                shared_steps=4 if m.birth=="lista" else None)


def train_scope(data,args,rows,method,birth,checkpoint,parent,held_bases=None):
    if checkpoint.is_file():
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        if (saved["seed"]!=args.seed or saved["fold"]!=args.fold
                or not np.array_equal(saved["fit_rows"],rows) or saved["variant"]!=args.variant
                or saved["arm"]!=args.arm):
            raise ValueError(f"Existing checkpoint identity mismatch: {checkpoint}")
        return Predictor(data,saved,args.device)
    bank=Donors(data,rows,method,learn_ranker(data,rows) if method=="S4" else None)
    scale=bank.fit_scale()
    torch.manual_seed(args.seed+args.fold)
    model=Editor(birth).to(args.device)
    model.ablation=args.variant if args.variant.startswith("remove_") else None
    inherited=None
    if parent is not None:
        inherited=torch.load(parent,map_location="cpu",weights_only=False)
        if not np.array_equal(rows,inherited["fit_rows"]) or inherited["seed"]!=args.seed:
            raise ValueError("Non-matching parent model fit")
        model.load_state_dict(inherited["model"],strict=True)
    # S2 is a same-weight blend and birth-off is its registered 400-update control.
    # S4 learns a ranker, then repeats exactly the S1b editor training budget on the
    # new donor identities, in addition to a same-weight retrieval-only intervention.
    fixed=args.arm=="S2"
    logs,dict_meta=[],{}
    if not fixed:
        raw=crossfit_inputs(data,rows,method,args.seed+23)
        base=raw["residue"]+raw["fill"]+raw["parts"].sum(1)
        if birth!="off":
            if held_bases is None:
                raise ValueError("Coupled dictionary requires isolated training residuals")
            base=held_bases
            residual=np.maximum(data.raman[rows]-base,0)
            cov=data.mask[rows]
            coords=as_tensors(dict(x=data.ir[rows],m=data.ir_mask[rows],y=residual,
                                   n=cov,codes=data.codes[rows]),args.device)
            w,atoms,dict_meta=dictionary(**coords,rank=16,seed=args.seed+args.fold)
            values=residual[(residual>.10)&cov]
            model.set_dictionary(w,atoms,np.median(values) if len(values) else .10)
        else:
            atoms=None
        supervision=targets(data,rows,raw,base,None if atoms is None else atoms.cpu().numpy())
        if atoms is not None:
            meta=atoms.cpu().numpy()
            low=(meta[:,3]>0)&(meta[:,0]<374)
            middle=(meta[:,3]>0)&(meta[:,0]>=800)&(meta[:,0]<1200)
            dict_meta.update(low_candidate_count=int(low.sum()),
                             low_training_exposures=int(supervision["birth_label_valid"][:,low].sum()),
                             low_supervised_positives=int(supervision["birth_label"][:,low].sum()),
                             band800_candidate_count=int(middle.sum()),
                             band800_supervised_positives=int(supervision["birth_label"][:,middle].sum()),
                             min_fit_fwhm=float(meta[meta[:,3]>0,2].min()),
                             probabilities_scale_rendered_height=False)
            dict_meta["birth_wiring"]=birth_wiring(model,raw,args.device)
        loss_variant=getattr(args,"parent_variant","registered") if model.ablation else args.variant
        weights={"event":.20 if loss_variant=="event_repair" else .10,
                 "guard":.04 if loss_variant=="guard_repair" else .02}
        logs=train_steps(model,data,rows,raw,supervision,seed=args.seed+args.fold,steps=args.steps,
                         weights=weights,device=args.device)
    state=dict(protocol="specbridge-v2-next",seed=args.seed,fold=args.fold,fit_rows=rows,fit_species=sorted(set(data.species[rows])),
               donor_method=method,amplitude=scale,ranker=bank.ranker,birth=birth,arm=args.arm,variant=args.variant,
               model=model.state_dict(),training=logs,dictionary=dict_meta,baseline=data.baseline_path,
               shift_mode="conditional",ablation=model.ablation,parent=str(parent) if parent else None,steps=0 if fixed else args.steps)
    put_torch(checkpoint,state)
    put_json(checkpoint.with_name("fit_provenance.json"),{k:v for k,v in state.items() if k not in ("model","ranker")})
    return Predictor(data,state,args.device)


def original_swap(data,rows):
    """Use the archived alternative IR identities on the external half-fold."""
    path=Path(__file__).resolve().parents[1]/"work/specbridge_v2_next/SpecBridge-V2/inputs/anchor_only/sprint1/execution/sprint1/A/seed-2026/F3"
    if not np.any(data.folds[rows]!=data.folds[rows][0]) and len(rows)==40:
        table=path/f"fold{data.folds[rows][0]}"/"fp130/query_swap.npz"
        if not table.is_file():
            raise FileNotFoundError(f"Missing frozen IR intervention roster: {table}")
        with np.load(table,allow_pickle=False) as z:
            swaps=dict(zip(z["sample_id"],z["swap_source_id"]))
        other=np.array([data.index[swaps[data.ids[i]]] for i in rows])
        if np.any(data.species[rows]==data.species[other]) or np.any(data.folds[rows]!=data.folds[other]):
            raise ValueError("Invalid archived IR swap")
        return np.where(data.ir_mask[rows]&data.ir_mask[other],data.ir[other],data.ir[rows]),other
    x,idx,_=swap_rows(data.ir[rows],data.ir_mask[rows],data.species[rows])
    return x,rows[idx]


def export_scope(p,rows,path,outer,refresh_fixed=False):
    d=p.data
    arm=p.state["arm"]
    mix=.05 if outer and arm in ("S2","S3a","S3b","birth-off","S4") and p.state.get("ablation")!="remove_B" else 0.
    swap,other=original_swap(d,rows)
    frozen=p.prepare(rows)
    conditions={"correct":{}}
    if outer:
        conditions.update(ordinary_swap=dict(query_ir=swap,amplitude_frozen=False),
                          fixed_swap=dict(query_ir=swap),fixed_swap_frozen_attention=dict(query_ir=swap,freeze_attention=True),
                          identity=dict(edit="identity",birth=False),
                          gain_only=dict(edit="gain",birth=False))
        if arm=="S2":
            for amount in (.05,.10):
                label="05" if amount==.05 else "10"
                conditions[f"b{label}"]=dict(fusion=amount)
                conditions[f"lowpass_b{label}"]=dict(fusion=amount,b_values=gaussian_filter1d(d.b[rows],12.,axis=1))
                conditions[f"background{label}"]=dict(fusion=amount,b_values=gaussian_filter1d(frozen["training_mean"],12.,axis=1))
                conditions[f"foreign_b{label}"]=dict(fusion=amount,b_values=d.b[other])
            conditions.update(no_b=dict(fusion=0.),no_fill=dict(fill=False))
        if arm in ("S3a","S3b"):
            conditions["same_weights_birth_off"]=dict(birth=False)
    for condition,options in conditions.items():
        fname=path/f"components_{condition}.npz"
        if refresh_fixed and condition!="fixed_swap_frozen_attention":
            continue
        if fname.exists():
            continue
        chunks=[]
        for start in range(0,len(rows),10):
            sl=slice(start,start+10)
            ix=rows[sl]
            fixed={k:v[sl] for k,v in frozen.items()}
            overrides={k:(v[sl] if isinstance(v,np.ndarray) else v) for k,v in options.items()}
            with torch.no_grad():
                out=p.predict(ix,frozen=fixed,fusion=overrides.pop("fusion",mix),**overrides)
            skip={"training_spectrum","keep_logits","donor_id_index"}
            arrays={k:v.detach().cpu().numpy() for k,v in out.items() if k not in skip}
            arrays.update(sample_id=d.ids[ix],species=d.species[ix],fold=d.folds[ix],score_half=d.halves[ix],
                          donor_id=d.ids[fixed["donor_index"]],swap_id=d.ids[other[sl]],seed=np.full(len(ix),p.state["seed"]),
                          donor_core=arrays["amplitude"][:,None]*d.raman[fixed["donor_index"]],
                          draft_fill=arrays["amplitude"][:,None]*np.where(fixed["coverage"],0.,fixed["training_mean"]),
                          legal_B=np.full(len(ix),outer),origin_cm=fixed["centres"])
            chunks.append(arrays)
        put_npz(fname,join_parts(chunks))


def activity(root,data):
    records=[]
    for location in ("outer","inner_0","inner_1","inner_2"):
        if location!="outer" and not (root/location/"components_correct.npz").exists():
            continue
        with np.load(root/location/"components_correct.npz",allow_pickle=False) as z:
            for i,sid in enumerate(z["sample_id"]):
                valid=z["donor_valid"][i] & (z["area"][i]>0)
                n=int(valid.sum())
                gain=z["gain"][i,valid]
                effective=z["effective_shift"][i,valid]
                quantile=np.quantile(gain,[.1,.5,.9]) if n else [None]*3
                records.append(dict(scope=location,sample_id=sid,species=z["species"][i],fold=int(z["fold"][i]),
                                    reported_n=n,gain_p10=quantile[0],gain_p50=quantile[1],gain_p90=quantile[2],
                                    frac_gain_below_030=float(np.mean(gain<.3)) if n else None,
                                    frac_gain_above_110=float(np.mean(gain>1.1)) if n else None,
                                    frac_near_identity=float(np.mean(abs(gain-1)<.05)) if n else None,
                                    effective_abs_cm=float(np.mean(abs(effective))) if n else None,
                                    moved_peak_n=int(np.count_nonzero(abs(effective)>1e-5))))
            valid=z["donor_valid"] & (z["area"]>0)
            g=z["gain"][valid]
            eff=z["effective_shift"][valid]
            if len(g):
                quantile=np.quantile(g,[.1,.5,.9])
                records.append(dict(scope=location,sample_id="ALL",species="ALL",fold=int(z["fold"][0]),
                                    reported_n=len(g),gain_p10=quantile[0],gain_p50=quantile[1],gain_p90=quantile[2],
                                    frac_gain_below_030=float((g<.3).mean()),frac_gain_above_110=float((g>1.1).mean()),
                                    frac_near_identity=float((abs(g-1)<.05).mean()),effective_abs_cm=float(np.abs(eff).mean()),
                                    moved_peak_n=int(np.count_nonzero(abs(eff)>1e-5))))
    with (root/"m2_activity.csv").open("w",encoding="utf8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    outer=root/"outer"
    with np.load(outer/"components_correct.npz",allow_pickle=False) as c, np.load(outer/"components_fixed_swap.npz",allow_pickle=False) as s:
        frozen_fields=("sample_id","donor_id","amplitude","original_parts","area","donor_coverage","deployment_support","origin_cm")
        fixed={key:bool(np.array_equal(c[key],s[key])) for key in frozen_fields}
        if not all(fixed.values()):
            raise ValueError(f"Unexpected change in immutable intervention inputs: {fixed}")
        valid=c["donor_valid"]&s["donor_valid"]
        report=dict(held_inputs=fixed,n_examples=len(c["sample_id"]),n_active_peaks=int(valid.sum()),
                    gain_changes=int((np.abs(c["gain"][valid]-s["gain"][valid])>1e-6).sum()),
                    kernel_changes=int((np.max(np.abs(c["shift_kernel"]-s["shift_kernel"]),axis=2)[valid]>1e-6).sum())
                        if "shift_kernel" in c and "shift_kernel" in s else None,
                    released_score_needs_separate_threshold_evaluation=True)
        put_json(root/"fixed_ir_intervention_inputs.json",report)
    strict=outer/"components_fixed_swap_frozen_attention.npz"
    if strict.exists():
        with np.load(outer/"components_correct.npz",allow_pickle=False) as c,np.load(strict,allow_pickle=False) as s:
            if "peak_attention" in c and not np.array_equal(c["peak_attention"],s["peak_attention"]):
                if not np.allclose(c["peak_attention"],s["peak_attention"],rtol=0,atol=1e-6):
                    raise ValueError("Frozen internal attention readout changed")


def base_for_training(data,args,rows,parent_root,scope):
    """Residual at each training row is predicted without its entire species group."""
    if scope=="outer":
        plans=[(name,fit,held) for name,fit,held in scopes(data,rows,args.seed+args.fold) if "/calibration" not in name]
    elif "/calibration/" not in scope:
        j=int(scope.split("_")[-1])
        plans=[(f"{scope}/calibration/split_{k}",np.setdiff1d(rows,h),h)
               for k,h in enumerate(random_groups(data,rows,args.seed+args.fold+31+j))]
    else:
        plans=[(f"{scope}/residual_fit_{k}",np.setdiff1d(rows,h),h)
               for k,h in enumerate(random_groups(data,rows,args.seed+args.fold+123))]
    values,order=[],[]
    for name,fit,held in plans:
        ck=parent_root/name/"model.pt"
        if not ck.is_file():
            if "/residual_fit_" not in name and not getattr(args,"locked_only",False):
                raise FileNotFoundError(ck)
            base_args=argparse.Namespace(**vars(args))
            base_args.arm="S1b"
            p=train_scope(data,base_args,fit,"S0p","off",ck,None)
        else:
            p=Predictor(data,torch.load(ck,map_location="cpu",weights_only=False),args.device)
        if set(p.state["fit_species"]) & set(data.species[held]) or set(p.state["fit_rows"])-set(rows):
            raise ValueError("Birth dictionary would see a held-out species")
        raw=p.prepare(held)
        values.append(_plain_spectrum(p.model,raw,args.device))
        order.extend(held)
    return np.concatenate(values)[[order.index(i) for i in rows]]


def smoke(data,args,root):
    rows=np.flatnonzero(data.folds!=args.fold)
    test=np.flatnonzero(data.folds==args.fold)
    assert len(np.unique(data.species[rows]))==66 and len(np.unique(data.species[test]))==22
    for h in (0,1):
        assert len(np.unique(data.species[test[data.halves[test]==h]]))==11
    bank=Donors(data,rows,"S0p")
    raw=bank.prepare(test[:4],bank.fit_scale())
    q=as_tensors(raw,args.device)
    torch.manual_seed(args.seed)
    model=Editor().to(args.device)
    original=q["residue"]+q["fill"]+q["parts"].sum(1)
    out=model(q)
    zero_error=float((out["training_spectrum"]-original).abs().max())
    assert zero_error<2e-6
    # Perturb a narrow asymmetric source across a real coverage boundary and an interior hole.
    axis=torch.arange(625,device=args.device)
    q["parts"]=torch.zeros_like(q["parts"])
    q["parts"][:,0,49:52]=torch.tensor([.2,.7,.1],device=args.device)
    q["parts"][:,1,99:102]=torch.tensor([.2,.7,.1],device=args.device)
    support=torch.ones_like(q["support"])
    support[:,51:54]=False
    q["parts"][:,0,51]=0.
    support[:,:40]=False
    support[:,102:]=False
    moves=q["shift"].clone()
    for k,off in enumerate(range(-4,5)):
        dest=axis+off
        legal=(dest>=0)&(dest<625)
        for step in range(0,abs(off)+1):
            pos=(axis+step*int(np.sign(off))).clamp(0,624)
            legal=legal.expand(len(support),-1)&support[:,pos]
        moves[:,k]=torch.where(legal,dest,axis)
    q["shift"]=moves
    q["valid"][:,:2]=True
    with torch.no_grad():
        model.shift_head.shared_z.fill_(.6)
    moved=model(q)["donor_parts"]
    area_error=float((moved.sum(2)-q["parts"].sum(2)).abs().max())
    cross=float((moved*~support[:,None]).abs().max())
    assert area_error<1e-6 and cross==0
    model=Editor().to(args.device)
    q=as_tensors(raw,args.device)
    opt=torch.optim.SGD(model.parameters(),lr=.02)
    # Use an asymmetric differentiable positional probe at zero shift.
    def probe():
        pred=model(q)
        return ((pred["donor_parts"]*torch.sin(axis*.33)).sum()/max(1,len(test[:4])))
    objective=probe()
    objective.backward()
    last=model.shift_head.readout[-1]
    final_grad=float(last.weight.grad.norm())
    initial=last.weight.detach().clone()
    opt.step()
    opt.zero_grad()
    probe().backward()
    upstream=float(model.shift_head.readout[0].weight.grad.norm())
    change=float((last.weight-initial).abs().max())
    assert min(final_grad,upstream,change)>0
    # The prediction entrypoint never accepts target masks. Mutate the score-only rows
    # independently of their legal reference library, then prepare + predict again.
    baseline=model(q)["training_spectrum"].detach()
    old_y,old_m=data.raman[test].copy(),data.mask[test].copy()
    try:
        data.raman[test]=old_y[::-1]
        data.mask[test]=~old_m
        new=bank.prepare(test[:4],bank.fit_scale())
        repeat=model(as_tensors(new,args.device))["training_spectrum"].detach()
    finally:
        data.raman[test]=old_y
        data.mask[test]=old_m
    leak=float((baseline-repeat).abs().max())
    assert leak==0.
    put_json(root/"smoke.json",dict(pass_checks=True,device=str(args.device),zero_edit_max_abs=zero_error,
             area_max_abs=area_error,cross_hole_mass=cross,first_readout_gradient=final_grad,
             one_step_change=change,upstream_after_step=upstream,score_target_permutation_max_difference=leak,
             train_species=66,score_species=22,adapt_species=11,score_axes=[1814,625]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--fold",type=int,required=True,choices=range(4))
    p.add_argument("--arm",required=True,choices=["smoke","S1a","S1b","S2","birth-off","S3a","S3b","S4"])
    p.add_argument("--device",default="cuda")
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--variant",default="registered",choices=["registered","event_repair","guard_repair","swap_repair",
                   "remove_shift","remove_gain","remove_B","remove_birth","remove_rerank"])
    p.add_argument("--parent-variant",default="registered",choices=["registered","event_repair","guard_repair","swap_repair"])
    p.add_argument("--limit-specimens",type=int)
    p.add_argument("--locked-only",action="store_true",help="Run one fixed configuration after its lock")
    args=p.parse_args()
    args.locked_only=args.locked_only or args.limit_specimens is not None or args.seed!=2026
    if args.device=="cpu":
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled=False
    data=Cohort(args.bundle,args.seed)
    folder=args.run/"main"/f"seed-{args.seed}"
    if args.variant!="registered":
        folder=folder/args.variant
    if args.limit_specimens is not None:
        folder=folder/f"pairs-{args.limit_specimens}"
    root=folder/args.arm/f"fold{args.fold}"
    root.mkdir(parents=True,exist_ok=True)
    if (root/"TRAIN_OK").exists():
        return
    if args.arm=="smoke":
        smoke(data,args,root)
    else:
        train=np.flatnonzero(data.folds!=args.fold)
        test=np.flatnonzero(data.folds==args.fold)
        if args.limit_specimens is not None:
            train=nested_pairs(data,train,args.limit_specimens,args.fold)
        parent_root=folder/"S1b"/f"fold{args.fold}"
        birth={"S3a":"nmf","S3b":"lista"}.get(args.arm,"off")
        method={"S1a":"S0","S4":"S4"}.get(args.arm,"S0p")
        scope_list=[("outer",train,test)]
        if not args.locked_only:
            scope_list.extend(scopes(data,train,args.seed+args.fold))
        if args.limit_specimens is not None and method!="S0":
            # Validate the actual deepest training folds before spending any GPU
            # updates. Both the training query and the candidate donor species are
            # excluded when counting five distinct density witnesses.
            failed=[]
            for location,fit,_ in scope_list:
                nested=[fit]
                if birth!="off" and args.locked_only:
                    nested += [np.setdiff1d(fit,h) for h in random_groups(data,fit,args.seed+args.fold)]
                if birth!="off" and "/calibration/" in location:
                    nested += [np.setdiff1d(fit,h) for h in random_groups(data,fit,args.seed+args.fold+123)]
                for sub in nested:
                    for h in random_groups(data,sub,args.seed+23):
                        active=np.setdiff1d(sub,h)
                        n=len(set(data.species[active]))
                        if n<7:
                            failed.append(dict(scope=location,training_species=n,minimum=7))
            if failed:
                put_json(root/"NOT_ESTIMABLE.json",dict(reason="fewer than five distinct foreign density witnesses after exclusions",
                         seed=args.seed,fold=args.fold,train_rows=train,failed=failed))
                return
        for name,fit,held in scope_list:
            start=time.monotonic()
            output=root/name
            ck=Path("model.pt") if name=="outer" else Path(name)/"model.pt"
            parent=None if args.arm in ("S1a","S1b","S4") else parent_root/ck
            reused={"remove_B":args.arm,"remove_birth":"birth-off","remove_rerank":"S1b"}.get(args.variant)
            if reused:
                source=args.run/"main"/f"seed-{args.seed}"
                if args.parent_variant not in ("registered","swap_repair"):
                    source=source/args.parent_variant
                if args.limit_specimens is not None:
                    source=source/f"pairs-{args.limit_specimens}"
                source=source/reused/f"fold{args.fold}"/ck
                state=torch.load(source,map_location="cpu",weights_only=False)
                if not np.array_equal(state["fit_rows"],fit) or state["seed"]!=args.seed:
                    raise ValueError(f"Nonmatching matched subtraction parent {source}")
                state.update(arm=args.arm,ablation=args.variant,variant=args.variant,reused_source=str(source))
                put_torch(root/ck,state)
                predictor=Predictor(data,state,args.device)
            else:
                bases=base_for_training(data,args,fit,parent_root,name) if birth!="off" and not (root/ck).is_file() else None
                predictor=train_scope(data,args,fit,method,birth,root/ck,parent,bases)
            export_scope(predictor,held,output,name=="outer")
            if args.arm=="S4" and name=="outer" and not reused and not args.variant.startswith("remove_"):
                state=dict(predictor.state)
                state["model"]=torch.load(parent_root/ck,map_location="cpu",weights_only=False)["model"]
                swap_only=Predictor(data,state,args.device)
                export_scope(swap_only,held,root/"retrieval_only",True)
                for label,method_name,ranking in (("density_only","S0p",None),
                                                  ("residual_only","S4_no_density",state["ranker"]),
                                                  ("retrieval_both_off","S0",None)):
                    alternative=dict(state,donor_method=method_name,ranker=ranking)
                    bank=Donors(data,fit,method_name,ranking)
                    alternative["amplitude"]=bank.fit_scale()
                    p_alt=Predictor(data,alternative,args.device)
                    export_scope(p_alt,held,root/label,True)
            print(f"{args.arm} fold={args.fold} {name} done ({time.monotonic()-start:.1f}s)",flush=True)
        for j in (range(3) if not args.locked_only else ()):
            cal=root/f"inner_{j}"/"calibration"
            parts=[]
            for k in range(3):
                with np.load(cal/f"split_{k}"/"components_correct.npz",allow_pickle=False) as z:
                    parts.append(dict(z))
            put_npz(cal/"components_correct.npz",join_parts(parts))
        activity(root,data)
    (root/"TRAIN_OK").write_text("complete\n",encoding="utf8")


if __name__=="__main__":
    main()
