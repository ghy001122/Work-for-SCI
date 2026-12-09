"""Train and score the frozen-fold, donor-free SpecBridge-X C lane."""

import csv
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.signal import find_peaks, peak_widths
from torch.nn import functional as F

from scripts.sbx_training_ops import lmm_pairs, peak_geometry, phys_lr_factor
from .surgery_models import PhysEvo, Pure1D, pure1d_channels, stripe_readout, trainable_count


ARMS = ("pure1d", "physevo", "hygiene")
BASELINE_DIR = "s0-v32-seed2026-20261202"
CONTINUED_DIR = "s0-b200plus50-20261207"
ROSTER = "train_with_source_params.npz"


def atomic_json(path, value):
    draft = path.with_suffix(".partial")
    draft.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draft.replace(path)


def atomic_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty score table")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    draft = path.with_suffix(".partial")
    with draft.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    draft.replace(path)


def atomic_torch(path, obj):
    draft = path.with_suffix(".partial")
    torch.save(obj, draft)
    draft.replace(path)


def kit_root(bundle):
    audit = Path(bundle) / "dec07audit"
    kit = audit / "work/s0-v32-20261202/SpectroGen_S0"
    if not (kit / ROSTER).is_file():
        raise FileNotFoundError(f"Missing frozen runner and roster under {kit}")
    if str(kit) not in sys.path:
        sys.path.insert(0, str(kit))
    return audit, kit


def baseline_files(audit):
    base = audit / "runs/autodl"
    compact = base / (BASELINE_DIR + "-oof")
    original = base / BASELINE_DIR / "stripe/seed-2026"
    continued = base / CONTINUED_DIR / "stripe/seed-2026/B200plus50/b200plus50_oof.npz"
    return dict(B=compact / "b_oof.npz" if (compact / "b_oof.npz").is_file() else original / "B/b_oof.npz",
                B_G=compact / "bg_oof.npz" if (compact / "bg_oof.npz").is_file() else original / "BG/bg_oof.npz",
                B200plus50=continued)


def load_baselines(audit, data):
    from score_s0 import join_predictions

    truth = data["sample_id"], data["species"], data["fold"]
    return {name: join_predictions(path, "pred", data, *truth)[0]
            for name, path in baseline_files(audit).items()}


def b_parent(bundle, audit, data, fold, seed):
    from stage0_gpu import COMMIT, CODEC_VERSION

    explicit = os.environ.get("SBX_B_WEIGHTS")
    project_run = "runs/autodl/" + BASELINE_DIR + "/stripe/seed-2026/B"
    known = [Path.cwd() / project_run, audit / project_run, Path("/root/autodl-tmp/Work_for_SCI") / project_run]
    if explicit:
        base = Path(explicit)
        known = [base, base / "B"]
    name = f"fold_{fold}"
    ckpt = next((p / name / "epoch_200/model.pth" for p in known
                 if (p / name / "epoch_200/model.pth").is_file()), None)
    if ckpt is None:
        raise FileNotFoundError(f"Frozen seed {seed} B {name} epoch_200 missing. Roots: {known}")
    record = json.loads((ckpt.parents[1] / "run.json").read_text(encoding="utf-8"))
    fit = data["sample_id"][data["fold"] != fold].tolist()
    heldout = data["sample_id"][data["fold"] == fold].tolist()
    expected = dict(variant="B", seed=seed, fold=fold, codec="stripe", codec_version=CODEC_VERSION["stripe"],
                    source_commit=COMMIT, epoch_blocks=[150, 50], updates=3000, train_ids=fit, heldout_ids=heldout)
    errors = [key for key, value in expected.items() if record.get(key) != value]
    if errors:
        raise ValueError(f"B200 checkpoint provenance mismatch at {ckpt}: {errors}")
    return ckpt.resolve(), record


def load_base(checkpoint, device, retain_reference=False):
    from stage0_gpu import get_upstream, make_models

    classes, _ = make_models(torch, get_upstream(None))
    base = classes["B"]().to(device)
    reference = torch.load(checkpoint, map_location="cpu", weights_only=True)
    base.load_state_dict(reference, strict=True)
    return base, reference if retain_reference else None


def multipeak_conditions(ir, masks, axis, train):
    """Only the 66 fit species determine robust scales for the observed IR features."""
    features = np.zeros((len(ir), 2), dtype=np.float64)
    n_peaks = np.zeros(len(ir), dtype=int)
    spacing = float(axis[1] - axis[0])
    for i, (values, mask) in enumerate(zip(ir, masks)):
        original = values[mask]
        scale = float(np.ptp(original))
        if not scale:
            continue
        intensity = (values - original.min()) / scale
        prominences, widths = [], []
        observed = np.flatnonzero(mask)
        for segment in np.split(observed, np.flatnonzero(np.diff(observed) != 1) + 1):
            if len(segment) < 3:
                continue
            value = intensity[segment]
            peaks, info = find_peaks(value, prominence=.10)
            if len(peaks):
                prominences.extend(info["prominences"])
                widths.extend(peak_widths(value, peaks, rel_height=.5)[0] * spacing)
        n_peaks[i] = len(prominences)
        if prominences:
            features[i] = np.median(prominences), np.median(widths)
    eligible = features[train][n_peaks[train] > 0]
    scale = np.quantile(eligible, .95, axis=0) if len(eligible) else np.ones(2)
    scale = np.where(scale > 0, scale, 1.)
    return (features / scale).astype(np.float32), n_peaks, scale


def select_fold(data, fold):
    train = np.flatnonzero(data["fold"] != fold)
    holdout = np.flatnonzero(data["fold"] == fold)
    sp = data["species"]
    check = (len(train), len(holdout), len(set(sp[train])), len(set(sp[holdout])))
    if check != (120, 40, 66, 22) or set(sp[train]) & set(sp[holdout]):
        raise ValueError(f"C lane expects the original 120/40, 66/22 fold, got {check}")
    return train, holdout


class DataViews:
    """Only source tensors enter inference; labels for updates are fit-fold slices."""

    def __init__(self, data, train, arm, variant):
        from stage0_gpu import modality_images, raw_features

        roster = np.arange(len(data["sample_id"]))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ir = torch.from_numpy(data["ir"])
        self.ir_mask = torch.from_numpy(data["ir_mask"])
        self.src = torch.from_numpy(raw_features(data, "ir", roster, None))
        self.original_src = self.src
        self.feature_state = None
        if arm == "hygiene" and variant != "loss_only":
            features, counts, scale = multipeak_conditions(data["ir"], data["ir_mask"], data["ir_axis"], train)
            self.src = torch.from_numpy(features)
            self.feature_state = dict(train_scale=scale.tolist(), n_peaks=counts.tolist(),
                                      normalized_features=features.tolist(), sample_id=data["sample_id"].tolist())
        self.ir_image = (torch.from_numpy(modality_images(data, "ir", roster, None, "stripe"))
                         if arm != "pure1d" else None)
        self.raman_image = (torch.from_numpy(modality_images(data, "raman", train, None, "stripe"))
                            if arm == "hygiene" else None)
        self.raman = torch.from_numpy(data["raman"][train])
        self.raman_mask = torch.from_numpy(data["raman_mask"][train])
        self.tgt = torch.from_numpy(raw_features(data, "raman", train, None))
        self.species = torch.from_numpy(np.unique(data["species"][train], return_inverse=True)[1])
        self.train = train

    def _image(self, source, rows):
        return None if source is None else source[rows].to(self.device, dtype=torch.float32) / 255.

    def query(self, rows, original=False):
        src = self.original_src if original else self.src
        return (self.ir[rows].to(self.device), self.ir_mask[rows].to(self.device),
                self._image(self.ir_image, rows), src[rows].to(self.device))

    def fit(self, rows):
        return self.query(self.train[rows]), (self.raman[rows].to(self.device), self.raman_mask[rows].to(self.device),
                self._image(self.raman_image, rows), self.tgt[rows].to(self.device), self.species[rows].to(self.device))


def ordinal_rng(seed, fold):
    return seed + 1009 * fold + 200001


def forward_model(arm, model, query):
    if arm == "hygiene":
        return model(query[2], query[3])[:4]
    return model(*query)


def training_terms(arm, variant, model, query, targets):
    y, mask, yimage, target_aux, species = targets
    pred, aux, mean, logvar = forward_model(arm, model, query)
    kl = -.5 * (1. + logvar - mean.square() - logvar.exp())
    if arm == "hygiene":
        image_bce = F.binary_cross_entropy(pred, yimage, reduction="sum")
        two_mse = F.mse_loss(aux, target_aux, reduction="sum")
        if variant == "condition_only":
            return dict(image_bce=image_bce, auxiliary_mse=two_mse, kl=kl.sum())
        return dict(image_bce=image_bce / pred.numel(), auxiliary_mse=two_mse / aux.numel(), kl=kl.mean())
    error = (pred - y).float().masked_fill(~mask, 0.).square().sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    _, ix = torch.unique(species, return_inverse=True)
    by_species = torch.zeros_like(error).scatter_add(0, ix, error)
    counts = torch.zeros_like(error).scatter_add(0, ix, torch.ones_like(error))
    mse = (by_species / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
    return dict(spectrum_mse=mse, auxiliary_mse=F.mse_loss(aux, target_aux), kl=kl.mean(),
                max_avg=.10 * peak_geometry(pred, y, mask, species).maxavg)


def group_components(model, arm):
    if arm == "physevo":
        return {"encoder1d": model.encoder1d, "film": model.film, "lora": model.lora,
                "renderer": model.renderer, "gate": model.gate}
    return {arm: model}


def param_list(component):
    return [component] if isinstance(component, torch.nn.Parameter) else list(component.parameters())


def optimizer_for(model, cfg, arm):
    groups = group_components(model, arm)
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    all_params = [p for comp in groups.values() for p in param_list(comp)]
    rate = float(cfg["hygiene_lr"] if arm == "hygiene" else cfg[arm]["new_lr"])
    opt_groups = [{"name": name, "params": param_list(comp), "lr": rate} for name, comp in groups.items()]
    ids = [id(p) for p in all_params]
    if set(ids) != trainable or len(ids) != len(trainable):
        raise ValueError("Optimizer parameter groups overlap or omit trainable parameters")
    return torch.optim.Adam(opt_groups, weight_decay=0.), rate


def grad_norm(parameters):
    squares = [p.grad.detach().double().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(squares).sum().sqrt()) if squares else 0.


def first_gradients(model, arm, terms):
    if arm == "hygiene":
        chosen = (model.fc_mu_img.weight, model.fc_logvar_img.weight)
    else:
        chosen = tuple(model.encoder1d.parameters())
    result = {}
    for name, loss in terms.items():
        gradients = torch.autograd.grad(loss, chosen, allow_unused=True, retain_graph=True)
        values = [g.detach().double().square().sum() for g in gradients if g is not None]
        result[name] = float(torch.stack(values).sum().sqrt()) if values else 0.
    if not all(math.isfinite(val) for val in result.values()):
        raise FloatingPointError("Nonfinite first-batch gradient")
    return result


def training_signature(args, data, train, holdout, updates, peak, checkpoint, channels):
    return dict(seed=args.seed, fold=args.fold, arm=args.arm, variant=args.variant, epoch_end=updates // 15,
                updates=updates, peak_lr=peak, warmup=50 if args.arm != "hygiene" else 0, channels=channels,
                order_seed=ordinal_rng(args.seed, args.fold), parent_B200=str(checkpoint) if checkpoint else None,
                source_dir=str(Path(args.source_dir).resolve()) if getattr(args, "source_dir", None) else None,
                mixup=args.lmm_mixup, train_ids=data["sample_id"][train].tolist(),
                heldout_ids=data["sample_id"][holdout].tolist())


def model_state(model):
    return {k: v for k, v in model.state_dict().items() if not isinstance(model, PhysEvo) or not k.startswith("base.")}


def restore_model(model, state):
    if not isinstance(model, PhysEvo):
        model.load_state_dict(state, strict=True)
        return
    expected_missing = {key for key in model.state_dict() if key.startswith("base.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != expected_missing or unexpected:
        raise ValueError("PhysEvo state does not contain exactly its registered adapters")


def save_progress(path, model, opt, identity, epoch, history, shuffle, mix_rng, resume):
    state = dict(signature=identity, epoch=epoch, model=model_state(model), history=history,
                 optimizer=opt.state_dict() if resume else None)
    if resume:
        state.update(torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                     shuffle_rng=shuffle.get_state(), mixture_rng=mix_rng.bit_generator.state,
                     python_rng=random.getstate())
    atomic_torch(path, state)


def restore_progress(model, opt, state, shuffle, mix_rng):
    restore_model(model, state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    shuffle.set_state(state["shuffle_rng"])
    mix_rng.bit_generator.state = state["mixture_rng"]
    random.setstate(state["python_rng"])


def masked_normalize(values, mask):
    low = values.masked_fill(~mask, torch.inf).amin(dim=1, keepdim=True)
    high = values.masked_fill(~mask, -torch.inf).amax(dim=1, keepdim=True)
    scale = torch.where((high > low) & mask.any(dim=1, keepdim=True), high - low, torch.ones_like(high))
    return ((values - torch.where(mask.any(dim=1, keepdim=True), low, 0.)) / scale).masked_fill(~mask, 0.)


def lmm_view(query, targets, arm, enabled, mix_rng, probability=.25, alpha=.4):
    # Distinct labels already belong to the same frozen processed relative-intensity
    # IR/Raman protocol. Preserve the separately observed intersections and exclude
    # pairs with no valid support. This is shape augmentation on relative scales.
    ir, ir_mask = query[:2]
    y, y_mask = targets[:2]
    n = len(ir) // 2
    if not n:
        return None
    i = torch.arange(n, device=ir.device)
    pair = torch.stack((i, i + n), dim=1)
    compatible = (ir_mask[i] & ir_mask[i + n]).any(dim=1) & (y_mask[i] & y_mask[i + n]).any(dim=1)
    return lmm_pairs(ir, y, ir_mask, y_mask, pairs=pair, compatible=compatible, arm=arm, stage="train66",
                     enabled=enabled, rng=mix_rng, probability=probability, alpha=alpha)


def lmm_objective(model, mixture):
    x, y, mx, my, _, _ = mixture
    pred = model(masked_normalize(x, mx), mx)[0]
    truth = masked_normalize(y, my)
    loss = (pred - truth).masked_fill(~my, 0.).square().sum(dim=1) / my.sum(dim=1).clamp_min(1)
    unique = torch.arange(len(x), device=x.device)
    return loss.mean() + .1 * peak_geometry(pred, truth, my, unique).maxavg


def baseline_replay(model, arm, query, data, first_id, seed, audit):
    from gpu_codec import read_codec
    from stage0_gpu import seed_for_query

    known = baseline_files(audit)["B"]
    with np.load(known, allow_pickle=False) as archive:
        ids = archive["sample_id"].tolist()
        if first_id not in ids:
            raise ValueError(f"B200 has no frozen cached prediction for {first_id}")
        pos = ids.index(first_id)
        cached = archive["pred"][pos]
        if not np.array_equal(archive["raman_axis"], data["raman_axis"]):
            raise ValueError("Frozen B replay Raman grid differs")
    model.eval()
    with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        seed_for_query(torch, first_id, seed)
        original = model.base if arm == "physevo" else model
        img = original(query[2], query[3])[0]
        replay, _ = read_codec("stripe", data["raman_axis"], img[0, 0].cpu().numpy())
        numeric = stripe_readout(img, data["raman_axis"])[0].cpu().numpy()
        delta_num = float(np.max(np.abs(replay - numeric)))
        if arm == "physevo":
            seed_for_query(torch, first_id, seed)
            bypass_out = model(*query, bypass=True)[0].cpu().numpy()
            delta_bypass = float(np.max(np.abs(replay - bypass_out)))
        else:
            delta_bypass = delta_num
    delta_cache = float(np.max(np.abs(cached - replay)))
    if max(delta_num, delta_bypass, delta_cache) > 1e-5:
        raise ValueError(f"Frozen B200 replay failed. readout {delta_num}, bypass {delta_bypass}, cache {delta_cache}")
    return dict(sample_id=first_id, stripe_numeric_max_delta=delta_num, bypass_max_delta=delta_bypass,
                frozen_oof_max_delta=delta_cache)


def make_archive(out, model, view, data, heldout, arm, identity):
    """Freeze numeric spectra first. The scoring truth is joined afterwards."""
    from stage0_gpu import seed_for_query, write_npz
    from score_s0 import score

    model.eval()
    rows = []
    t0 = time.monotonic()
    with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for i in heldout:
            seed_for_query(torch, data["sample_id"][i], identity["seed"])
            query = view.query(np.asarray([i]))
            pred = forward_model(arm, model, query)[0]
            if arm == "hygiene":
                pred = stripe_readout(pred, data["raman_axis"])
            rows.append(pred[0].cpu().numpy())
    torch.cuda.synchronize()
    prediction = np.asarray(rows)
    latency = time.monotonic() - t0
    if prediction.shape != (40, 625) or not np.isfinite(prediction).all() or (prediction < -1e-6).any():
        raise ValueError("C lane must generate 40 finite nonnegative held-out spectra")
    ids, species, folds = (data[k][heldout] for k in ("sample_id", "species", "fold"))
    write_npz(out / "predictions.npz", pred=prediction, sample_id=ids, species=species, fold=folds,
              raman_axis=data["raman_axis"], seed=identity["seed"], missing_fraction=0.)
    sample, by_species, summary = score(data["raman"][heldout], data["raman_axis"], data["raman_mask"][heldout],
                                        ids, species, folds, prediction, dict(model=arm, variant=identity["variant"]))
    atomic_csv(out / "sample.csv", sample)
    atomic_csv(out / "species.csv", by_species)
    atomic_csv(out / "metrics.csv", [summary])
    return latency


def run(args):
    """Run one official 2026 fold. `long` explicitly resumes the frozen P0 50 epochs."""
    from types import SimpleNamespace

    args = SimpleNamespace(**vars(args))
    args.variant = getattr(args, "variant", None) or "main"
    args.lmm_mixup = bool(getattr(args, "lmm_mixup", False) or args.config["lmm_mixup"]["enabled"])
    accepted = {"hygiene": {"main", "condition_only", "loss_only"}, "pure1d": {"main", "long"},
                "physevo": {"main"}}
    if (args.seed != 2026 or args.fold not in range(4) or args.arm not in accepted
            or args.variant not in accepted[args.arm] or (args.lmm_mixup and args.arm != "pure1d")):
        raise ValueError("Invalid seed, fold, arm, or variant for the 2026 C lane")
    if not torch.cuda.is_available():
        raise RuntimeError("Official C folds require the GPU interval")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arm, variant, out = args.arm, args.variant, Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    for readout in (["epoch_200", "epoch_250"] if variant == "long" else []):
        (out / readout).mkdir(exist_ok=True)
    audit, kit = kit_root(args.bundle)
    from stage0_gpu import load_data

    data = load_data(kit / ROSTER)
    fit, heldout = select_fold(data, args.fold)
    view = DataViews(data, fit, arm, variant)
    device = view.device
    cfg = args.config["surgery"]
    if int(cfg["batch"]) != 8 or int(cfg["warm_epochs"]) != 50:
        raise ValueError("C P0 must use batch 8 and 50 training epochs")
    peaks = args.config["lmm_mixup"]
    fold_seed = ordinal_rng(args.seed, args.fold)
    torch.manual_seed(fold_seed)
    torch.cuda.manual_seed_all(fold_seed)
    random.seed(fold_seed)
    shuffle = torch.Generator().manual_seed(fold_seed)
    mix_rng = np.random.default_rng(fold_seed)
    if arm == "pure1d":
        channels, param_budget = pure1d_channels(data["raman_axis"])
        model = Pure1D(channels, data["raman_axis"]).to(device)
        parent = replay = None
        if abs(trainable_count(model) / param_budget - 1.) > .10:
            raise ValueError("The Pure-1D fitted width misses the parameter-budget bound")
    else:
        parent, _ = b_parent(args.bundle, audit, data, args.fold, args.seed)
        base, _ = load_base(parent, device)
        if arm == "physevo":
            model = PhysEvo(base, data["raman_axis"], cfg["physevo"]["mix_gate_logit_init"]).to(device)
        else:
            model = base
        channels, param_budget = None, None
        replay = baseline_replay(model, arm, view.query(heldout[:1], original=True), data,
                                 str(data["sample_id"][heldout[0]]), args.seed, audit)
    opt, peak = optimizer_for(model, cfg, arm)
    epoch0, epoch_last = (50, 250) if variant == "long" else (0, 50)
    identity = training_signature(args, data, fit, heldout, 15 * epoch_last, peak, parent, channels)
    restart = out / "restart.pt"
    history = []
    complete = out / "checkpoint.pt"
    if (out / "EVALUATED").is_file():
        existing = json.loads((out / "run.json").read_text(encoding="utf-8"))
        if existing["signature"] != identity or not complete.is_file() or not (out / "predictions.npz").is_file():
            raise ValueError("C completion marker does not describe this fold configuration")
        return
    if complete.is_file():
        state = torch.load(complete, map_location="cpu", weights_only=True)
        if state["signature"] != identity or state["epoch"] != epoch_last:
            raise ValueError("Refusing a C checkpoint from another executable fold")
        restore_model(model, state["model"])
        epoch_finished, history = state["epoch"], state["history"]
        del state
    elif restart.is_file() or variant == "long":
        previous = restart if restart.is_file() else Path(args.source_dir) / "checkpoint.pt"
        state = torch.load(previous, map_location="cpu", weights_only=True)
        saved = state["signature"]
        if previous == restart:
            if saved != identity:
                raise ValueError("Refusing a C restart from another executable fold")
        else:
            expected = {**identity, "variant": "main", "epoch_end": 50, "updates": 750, "source_dir": None}
            if saved != expected or state["epoch"] != 50:
                raise ValueError("Long run must continue the same 2026 Pure-1D official fold at step 750")
        restore_progress(model, opt, state, shuffle, mix_rng)
        epoch_finished, history = state["epoch"], state["history"]
        del state
    else:
        epoch_finished = epoch0
    loader = torch.utils.data.DataLoader(torch.arange(len(fit)), batch_size=8, shuffle=True, generator=shuffle)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(epoch_finished + 1, epoch_last + 1):
        model.train()
        then = time.monotonic()
        epoch_rows = []
        for batch, ix in enumerate(loader, 1):
            step = (epoch - 1) * 15 + batch
            lr = peak if arm == "hygiene" else peak * phys_lr_factor(step - epoch0 * 15, (epoch_last - epoch0) * 15)
            for group in opt.param_groups:
                group["lr"] = lr
            query, targets = view.fit(ix)
            opt.zero_grad(set_to_none=True)
            terms = training_terms(arm, variant, model, query, targets)
            mixture = lmm_view(query, targets, arm, args.lmm_mixup, mix_rng,
                               probability=float(peaks["probability"]), alpha=float(peaks["alpha"]))
            if mixture is not None:
                terms["lmm_augmented_spectrum"] = lmm_objective(model, mixture)
            if step == 1:
                atomic_json(out / "first_gradients.json", first_gradients(model, arm, terms))
            loss = sum(terms.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {arm} objective at fold {args.fold} step {step}")
            loss.backward()
            opt.step()
            epoch_rows.append(dict(step=step, epoch=epoch, lr=lr, loss=float(loss.detach()),
                                   synthetic_count=len(mixture[-1]) if mixture is not None else 0,
                                   **{name: float(term.detach()) for name, term in terms.items()}))
            if arm == "physevo":
                epoch_rows[-1].update(gate=float(model.gate.sigmoid().detach()), gate_logit_grad=float(model.gate.grad))
        torch.cuda.synchronize()
        epoch_rows[-1]["epoch_seconds"] = time.monotonic() - then
        history.extend(epoch_rows)
        if variant == "long" and epoch == 200:
            make_archive(out / "epoch_200", model, view, data, heldout, arm, identity)
            save_progress(out / "epoch_200/checkpoint.pt", model, opt, identity, epoch, history, shuffle, mix_rng, True)
        if epoch % 10 == 0 and epoch != epoch_last:
            save_progress(restart, model, opt, identity, epoch, history, shuffle, mix_rng, True)
        if epoch % 10 == 0:
            print(f"C {arm}/{variant} fold={args.fold} epoch={epoch} step={epoch * 15} lr={lr:.7g}", flush=True)
    if not complete.is_file():
        save_progress(complete, model, opt, identity, epoch_last, history, shuffle, mix_rng, arm != "hygiene")
    inference_time = make_archive(out, model, view, data, heldout, arm, identity)
    if variant == "long":
        make_archive(out / "epoch_250", model, view, data, heldout, arm, identity)
    if len(history) != epoch_last * 15 or history[-1]["step"] != epoch_last * 15:
        raise ValueError("C checkpoint did not preserve the full authorized optimizer-step ledger")
    atomic_csv(out / "training.csv", history)
    if view.feature_state is not None:
        atomic_json(out / "hygiene_features.json", view.feature_state)
    parameter_counts = {g["name"]: sum(p.numel() for p in g["params"]) for g in opt.param_groups}
    meta = dict(signature=identity, replay=replay, steps=len(history), reported_epoch=epoch_last,
                trainable_parameters=trainable_count(model), parameter_counts=parameter_counts,
                peak_memory_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
                pure1d_comparison_parameter_budget=param_budget,
                training_seconds=sum(row.get("epoch_seconds", 0.) for row in history if row["epoch"] > epoch0),
                inference_seconds=inference_time, method="50 轮＋续训" if variant == "long" else "50 轮")
    atomic_json(out / "run.json", meta)
    atomic_json(out / "EVALUATED", dict(arm=arm, variant=variant, fold=args.fold, steps=len(history)))
    if restart.is_file():
        restart.unlink()


def frozen_delta(base, reference):
    maxima = []
    for name, current in base.state_dict().items():
        value = current.detach().cpu()
        original = reference[name]
        if not torch.equal(value, original):
            flat, expected = value.flatten(), original.flatten()
            maxima.extend(float((a.double() - b.double()).abs().max()) for a, b in zip(flat.split(1 << 20),
                                                                                       expected.split(1 << 20)))
    return max(maxima, default=0.)


def smoke(args, batch_ids=None):
    """One real update and independent operator checks on the fixed fold-0 batch."""
    if args.seed != 2026 or (getattr(args, "fold", 0) not in (0, None)) or not torch.cuda.is_available():
        raise ValueError("Surgery smoke requires a real GPU batch for seed 2026 fold 0")
    audit, kit = kit_root(args.bundle)
    from stage0_gpu import load_data

    data = load_data(kit / ROSTER)
    fit, heldout = select_fold(data, 0)
    if batch_ids is None:
        batch_ids = data["sample_id"][fit[:8]].tolist()
    train_id = {str(sid): i for i, sid in enumerate(data["sample_id"][fit])}
    if len(batch_ids) != 8 or len(set(batch_ids)) != 8 or not set(batch_ids).issubset(train_id):
        raise ValueError("Surgery smoke got samples outside the declared real 8-query fold-0 batch")
    indices = np.asarray([train_id[x] for x in batch_ids])
    cfg = args.config["surgery"]
    source, _ = b_parent(args.bundle, audit, data, 0, args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(ordinal_rng(args.seed, 0))
    torch.cuda.manual_seed_all(ordinal_rng(args.seed, 0))
    phys_view = DataViews(data, fit, "physevo", "main")
    base, reference = load_base(source, phys_view.device, retain_reference=True)
    model = PhysEvo(base, data["raman_axis"], cfg["physevo"]["mix_gate_logit_init"]).to(phys_view.device)
    query, truth = phys_view.fit(indices)
    replay = baseline_replay(model, "physevo", phys_view.query(heldout[:1], original=True), data,
                             str(data["sample_id"][heldout[0]]), args.seed, audit)
    optimizer, peak = optimizer_for(model, cfg, "physevo")
    registered = [p for group in optimizer.param_groups for p in group["params"]]
    registered_ids = {id(p) for p in registered}
    complete_ids = {id(p) for p in model.parameters() if p.requires_grad}
    before = float(model.gate.detach().sigmoid())
    before_logit = float(model.gate.detach())
    schedule = [peak * phys_lr_factor(step) for step in (1, 50, 750)]
    for group in optimizer.param_groups:
        group["lr"] = schedule[0]
    model.train()
    separate = training_terms("physevo", "main", model, query, truth)
    pool_physics = float(separate["max_avg"].detach())
    pool_grad = first_gradients(model, "physevo", {"pool": separate["max_avg"]})["pool"]
    sum(separate.values()).backward()
    gate_grad = float(model.gate.grad)
    encoder_grad = grad_norm(model.encoder1d.parameters())
    head_grad = grad_norm(model.renderer.parameters())
    optimizer.step()
    after = float(model.gate.detach().sigmoid())
    frozen = frozen_delta(base, reference)
    gained_hygiene_params = [p for p in base.parameters() if not p.requires_grad]
    for p in gained_hygiene_params:
        p.requires_grad_(True)
    hygiene_optimizer, _ = optimizer_for(base, cfg, "hygiene")
    hygiene_lr = hygiene_optimizer.param_groups[0]["lr"]
    for p in gained_hygiene_params:
        p.requires_grad_(False)
    smoke_extra = dict(batch_ids=batch_ids, replay=replay, physevo_pool_gradient_norm=pool_grad,
                       phys_trainable_parameters=trainable_count(model), hygiene_lr=hygiene_lr)
    summary = dict(new_group_components=[g["name"] for g in optimizer.param_groups],
                   duplicate_optimizer_parameters=len(registered) - len(registered_ids),
                   unregistered_trainable_parameters=len(complete_ids - registered_ids),
                   frozen_optimizer_parameters=sum(not p.requires_grad for p in registered),
                   base_unfrozen_count=sum(p.requires_grad for p in base.parameters()), base_unfrozen_lrs=[],
                   configured_new_lr=peak, actual_new_lr_step1=optimizer.param_groups[0]["lr"],
                   schedule_probe_lr_step50=schedule[1], schedule_probe_lr_final=schedule[2],
                   gate_logit_before=before_logit, gate_before=before, gate_after=after, gate_logit_grad=gate_grad,
                   encoder_grad_norm=encoder_grad, renderer_grad_norm=head_grad, frozen_base_max_delta=frozen,
                   identity_bypass_max_delta=replay["bypass_max_delta"], hygiene_lr=hygiene_lr, physevo_pool_loss=pool_physics)
    del separate, optimizer, hygiene_optimizer, gained_hygiene_params, model, base, reference
    gc.collect()
    torch.cuda.empty_cache()

    pure_view = DataViews(data, fit, "pure1d", "main")
    pure_query, pure_truth = pure_view.fit(indices)
    width, parameter_budget = pure1d_channels(data["raman_axis"])
    pure = Pure1D(width, data["raman_axis"]).to(pure_view.device)
    pure_opt, rate = optimizer_for(pure, cfg, "pure1d")
    for group in pure_opt.param_groups:
        group["lr"] = rate * phys_lr_factor(1)
    terms = training_terms("pure1d", "main", pure, pure_query, pure_truth)
    pure_grad = first_gradients(pure, "pure1d", {"pool": terms["max_avg"]})["pool"]
    sum(terms.values()).backward()
    pure_opt.step()
    if pool_grad <= 0. or pure_grad <= 0.:
        raise ValueError("The real C smoke does not propagate the pooling loss through both encoders")

    lmm = args.config["lmm_mixup"]
    ordinary = lmm_view(pure_query, pure_truth, "pure1d", bool(lmm["enabled"]), np.random.default_rng(args.seed))
    probe = lmm_view(pure_query, pure_truth, "pure1d", True, np.random.default_rng(args.seed), probability=1.,
                     alpha=float(lmm["alpha"]))
    if probe is None:
        raise ValueError("No compatible training specimens for the same-batch LMM probe")
    x, y, xm, ym, weight, paired = probe
    a, b = paired.unbind(dim=1)
    pure_ir, pure_mask = pure_query[:2]
    pure_raman, pure_raman_mask = pure_truth[:2]
    def expected(v, mask):
        return (weight[:, None] * v[a] + (1. - weight[:, None]) * v[b]).masked_fill(~mask, 0.)
    mismatch = int((xm != (pure_mask[a] & pure_mask[b])).sum() + (ym != (pure_raman_mask[a] & pure_raman_mask[b])).sum())
    inference_mixture = lmm_view(pure_query, pure_truth, "pure1d", False, np.random.default_rng(args.seed))
    artificial_count = 0 if inference_mixture is None else len(inference_mixture[-1])
    summary.update(pure1d_pool_loss=float(terms["max_avg"].detach()),
                   mixup_default_synthetic_count=0 if ordinary is None else len(ordinary[-1]),
                   mixup_enabled_arms=lmm["arms"], mixup_lambda=float(weight[0]),
                   mixup_expected_max_abs_error=max(float((x - expected(pure_ir, xm)).abs().max()),
                                                    float((y - expected(pure_raman, ym)).abs().max())),
                   mixup_wrong_mask_count=mismatch, artificial_eval_count=artificial_count)
    smoke_extra.update(pure1d_pool_gradient_norm=pure_grad, pure1d_width=width,
                       pure1d_trainable_parameters=trainable_count(pure), physevo_budget=parameter_budget,
                       mixup_pairs=paired.cpu().tolist(), mixup_lambdas=weight.cpu().tolist())
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    atomic_json(out / "surgery_probe_details.json", smoke_extra)
    return summary


def merge_predictions(out, data, readout=None):
    pred = np.zeros_like(data["raman"])
    for fold in range(4):
        folder = out / f"fold{fold}"
        if not (folder / "EVALUATED").is_file():
            raise FileNotFoundError(f"Cannot aggregate an incomplete C fold: {folder}")
        if readout is not None:
            folder = folder / readout
        rows = data["fold"] == fold
        with np.load(folder / "predictions.npz", allow_pickle=False) as archive:
            for key in ("sample_id", "species", "fold"):
                if not np.array_equal(archive[key], data[key][rows]):
                    raise ValueError(f"C fold {fold} identity or alignment changed: {key}")
            if (archive["pred"].shape != (40, 625) or not np.isfinite(archive["pred"]).all()
                    or not np.array_equal(archive["raman_axis"], data["raman_axis"])):
                raise ValueError(f"C fold {fold} output does not use the frozen grid")
            pred[rows] = archive["pred"]
    return pred


def summarize(args):
    """Merge validated fold archives, compare to the three fixed reference spectra."""
    from report.race_report import read_rows, retrieval

    audit, kit = kit_root(args.bundle)
    from stage0_gpu import load_data, write_npz
    from score_s0 import score

    data = load_data(kit / ROSTER)
    out = Path(args.out)
    variant = getattr(args, "variant", None) or "main"
    baselines = load_baselines(audit, data)
    name = args.arm if variant == "main" else f"{args.arm}_{variant}"
    runs = {name: merge_predictions(out, data)} if variant != "long" else {
        f"pure1d_{epoch}": merge_predictions(out, data, f"epoch_{epoch}") for epoch in (200, 250)}
    candidates = dict(**baselines, **runs)
    columns = [data[k] for k in ("raman", "raman_axis", "raman_mask", "sample_id", "species", "fold")]
    retrieval_path = audit / "runs/autodl/s3-ablations-20261202/retrieval/query_ranks.csv"
    queries = {r["sample_id"] for r in read_rows(retrieval_path)}
    if len(queries) != 72:
        raise ValueError("C report requires the original 72 Raman-only query IDs")
    scores, by_species, samples, ranks, pairs = [], [], [], [], []
    per_model, top_by_model = {}, {}
    for label, prediction in candidates.items():
        row, group, summary = score(*columns, prediction, {"model": label})
        per_model[label] = {item["species"]: item for item in group}
        query_rows, rank_metrics = retrieval(prediction, data, queries, {"model": label})
        top = defaultdict(list)
        for item in query_rows:
            top[item["species"]].append(item["top1"])
        top_by_model[label] = {sp: float(np.mean(hits)) for sp, hits in top.items()}
        scores.append(dict(**summary, **rank_metrics))
        samples.extend(row)
        by_species.extend(group)
        ranks.extend(query_rows)
        if label in runs:
            prefix = "predictions.npz" if len(runs) == 1 else f"{label}_predictions.npz"
            write_npz(out / prefix, pred=prediction, raman_axis=data["raman_axis"], seed=args.seed,
                      sample_id=data["sample_id"], species=data["species"], fold=data["fold"], missing_fraction=0.)

    def interval(values):
        values = np.asarray(values, dtype=float)
        rng = np.random.default_rng(args.seed)
        sample = values[rng.integers(len(values), size=(10000, len(values)))].mean(axis=1)
        lo, hi = np.quantile(sample, (.025, .975))
        return dict(delta=float(values.mean()), low95=float(lo), high95=float(hi), species=len(values))

    for proposed in runs:
        for baseline in baselines:
            a, b = per_model[proposed], per_model[baseline]
            for key in ("rmse", "peak_f1", "fp_per_spectrum", "recall"):
                delta = [row[key] - b[sp][key] for sp, row in sorted(a.items())
                         if row[key] is not None and b[sp][key] is not None]
                pairs.append(dict(model=proposed, baseline=baseline, metric=key, **interval(delta)))
            qa, qb = top_by_model[proposed], top_by_model[baseline]
            pairs.append(dict(model=proposed, baseline=baseline, metric="top1",
                              **interval([qa[sp] - qb[sp] for sp in sorted(qa)])))
    atomic_csv(out / "summary.csv", scores)
    atomic_csv(out / "species.csv", by_species)
    atomic_csv(out / "sample.csv", samples)
    atomic_csv(out / "query_ranks.csv", ranks)
    atomic_csv(out / "paired_intervals.csv", pairs)
    if name == "hygiene":
        gate = {r["metric"]: r["delta"] for r in pairs if r["baseline"] == "B200plus50"}
        approved = gate["rmse"] < 0. and gate["peak_f1"] > 0.
        atomic_json(out / "hygiene_gate.json", dict(eligible=approved, deltas=gate, rule="RMSE < 0 and peak_F1 > 0",
                    on_ineligible="单因素贡献未验证，种子 2026 合并版与 B200+50 未达联合点估计门槛"))
    atomic_json(out / "EVALUATED", dict(arm=args.arm, variant=variant, folds=[0, 1, 2, 3], candidates=list(runs)))
