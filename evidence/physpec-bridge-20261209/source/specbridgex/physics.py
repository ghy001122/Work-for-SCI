"""Seven CPU physics comparisons and independent theory/measured window entry points."""

from collections import defaultdict
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from specbridgex.b_crd import (build_crd_cases, DELTA, effective_info, energy_accounting, HISTORICAL,
                              NOISE, posterior_risk, projector, RAMAN_AXIS, teacher_information)
from specbridgex.b_measured import FoldLibrary, MeasuredData, PhysicalShift, measured_loss, normalize_visible, predict_views


PHYSICS_CELLS = [("none", "off")] + [(arm, pc) for arm in ("raw", "schur", "shuffled") for pc in ("off", "on")]
PHYSICS_REPEATS = {"none": 1, "raw": 1, "schur": 1, "shuffled": 3}
STEPS = 400
NUMERICS_VERSION = "b_shift_cpu_aten_20261208"


def write_json(path, value):
    temp = path.with_name(path.name + ".pending")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    temp = path.with_name(path.name + ".pending")
    columns = list(dict.fromkeys(name for row in rows for name in row))
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save_npz(path, **arrays):
    temp = path.with_name(path.name + ".pending")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def save_torch(path, value):
    temp = path.with_name(path.name + ".pending")
    torch.save(value, temp)
    temp.replace(path)


def device_for_run():
    if torch.cuda.is_available() and os.environ.get("SBX_B_USE_GPU") == "1":
        return torch.device("cuda:0")
    torch.set_num_threads(max(1, int(os.environ.get("SBX_CPU_THREADS", "2"))))
    # AutoDL Torch 2.0 oneDNN Conv1d backward can return nonzero gradients for zero upstream gradients.
    # Use the native ATen CPU path for the same operators, model, losses and scheduled updates.
    torch.backends.mkldnn.enabled = False
    return torch.device("cpu")


def _corrupted_endpoints(case, records_seed, stress=0.0):
    rng = np.random.default_rng(records_seed + int(case.source_record))
    ends = case.endpoints.astype(float) + rng.normal(0, NOISE, case.endpoints.shape)
    if stress:
        n = case.nuisance.shape[1]
        shared = rng.normal(size=(len(ends), 1, n))
        independent = rng.normal(size=(*ends.shape[:2], n))
        ends += stress * ((shared + independent) / np.sqrt(2) @ case.nuisance.T)
    return ends


def _endpoint_prediction(model, case, device, seed, stress=0.0):
    x = _corrupted_endpoints(case, seed, stress).reshape(-1, len(case.reference))
    visible = np.broadcast_to(HISTORICAL, x.shape).copy()
    reference = np.broadcast_to(case.reference, x.shape)
    peak_positions = np.broadcast_to(case.centers, (len(x), len(case.centers))).copy()
    tensor = lambda array: torch.as_tensor(array, device=device)
    _, shift = model.conditional(tensor(normalize_visible(x, visible)), tensor(visible),
                                 tensor(normalize_visible(reference, visible)), tensor(visible),
                                 tensor(peak_positions.astype(np.float32)),
                                 tensor(np.ones(peak_positions.shape, dtype=bool)), mode="conditional")
    shift = shift.reshape(-1, 2, len(case.centers))
    derivative = (shift[:, 1] - shift[:, 0]).T / (2 * DELTA)
    return shift, derivative


def _teacher_target(case, arm, repeat, seed):
    info = teacher_information(case, "raw" if arm == "raw" else "schur")
    values, vectors = np.linalg.eigh(info)
    basis = vectors[:, values >= 1]
    true = case.mode_jacobian @ basis
    target = true.copy()
    if arm == "shuffled":
        rng = np.random.default_rng(np.random.SeedSequence([seed, repeat, int(case.source_record), 931]))
        for j in range(target.shape[1]):
            if len(target) == 1:
                target[:, j] *= -1
            else:
                permutation = rng.permutation(len(target))
                signs = rng.choice([-1, 1], len(target))
                scrambled = target[permutation, j] * signs
                target[:, j] = -target[:, j] if np.array_equal(scrambled, target[:, j]) else scrambled
        if not np.allclose(np.linalg.norm(target, axis=0), np.linalg.norm(true, axis=0), atol=1e-8):
            raise AssertionError("Pseudo-teacher must preserve every retained-direction norm")
    return basis, target, dict(material=case.identity, observable_rank=basis.shape[1],
                              projected_target_norm=float(np.linalg.norm(target)),
                              directional_norm_delta=float(np.max(np.abs(np.linalg.norm(target, axis=0) -
                                                                        np.linalg.norm(true, axis=0)), initial=0)),
                              target_difference_norm=float(np.linalg.norm(target - true)),
                              endpoint_shapes=list(case.endpoints.shape))


def _gradient_step(real_loss, theoretical_loss, params, pcgrad):
    left = torch.autograd.grad(real_loss, params, allow_unused=True)
    right = torch.autograd.grad(theoretical_loss, params, allow_unused=True)
    left = tuple(torch.zeros_like(p) if g is None else g for p, g in zip(params, left))
    right = tuple(torch.zeros_like(p) if g is None else g for p, g in zip(params, right))
    left_double = tuple(x.double() for x in left)
    right_double = tuple(x.double() for x in right)
    norm_l = sum(x.square().sum() for x in left_double)
    norm_r = sum(x.square().sum() for x in right_double)
    product = sum((x * y).sum() for x, y in zip(left_double, right_double))
    if not torch.isfinite(torch.stack((norm_l, norm_r, product))).all():
        raise FloatingPointError("Non-finite measured or theoretical physics gradient")
    left_squared, cross = norm_l.item(), product.item()
    conflict = cross < 0 and left_squared > 0
    projection = cross / left_squared if pcgrad == "on" and conflict else 0.0
    for p, x, y in zip(params, left, right):
        p.grad = x + y - projection * x
    denominator = (norm_l * norm_r).sqrt().item()
    return dict(measured_gradient_norm=float(norm_l.sqrt().item()), theoretical_gradient_norm=float(norm_r.sqrt().item()),
                gradient_cosine=cross / denominator if denominator else None,
                projected_conflict=bool(pcgrad == "on" and conflict))


def _measured_training_batches(data, library, indices):
    y, ym = data.truth(indices)
    donor, missing = [], []
    for start in range(0, len(indices), 16):
        rows = indices[start:start + 16]
        found = library.find_donors(data.raw[rows], data.mask[rows], data.species[rows])
        donor.extend(found[0]); missing.extend(found[1])
    donors = np.asarray(donor)
    shifts, matched = library.registration_targets(y, ym, donors)
    x = normalize_visible(data.raw[indices], data.mask[indices])
    entries = (x, data.mask[indices], donors, missing, np.where(ym, y, 0), ym, shifts, matched)
    return tuple(torch.as_tensor(np.asarray(entry), device=library.device) for entry in entries)


def fit_shift_teacher(data, library, indices, cases, arm, pcgrad, repeat, seed, fold, out):
    """Fit one fixed update budget, checkpointing every 100 steps for the same protocol."""
    out.mkdir(parents=True, exist_ok=True)
    if library.device.type == "cpu" and torch.backends.mkldnn.enabled:
        raise RuntimeError("CPU physics requires the verified native ATen backward path from device_for_run()")
    checkpoint = out / "transfer.pt"
    if checkpoint.is_file() and (out / "training.csv").is_file() and (out / "teacher_target_audit.csv").is_file():
        return load_transfer(checkpoint, library.device, expected_fold=fold, expected_ids=data.ids[indices])
    torch.manual_seed(seed + fold * 107)
    model = PhysicalShift().to(library.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    params = tuple(model.transfer.parameters())
    tensors = _measured_training_batches(data, library, indices)
    ordered_species = sorted(set(data.species[indices]))
    by_species = [np.flatnonzero(data.species[indices] == species) for species in ordered_species]
    if len(by_species) < 8:
        raise ValueError("Physics training needs eight different measured species per batch")
    rng_m = np.random.default_rng(seed + fold * 291)
    batches = [np.asarray([rng_m.choice(by_species[s]) for s in rng_m.choice(len(by_species), 8, replace=False)])
               for _ in range(STEPS)]
    rng_t = np.random.default_rng(seed + fold * 307)
    theory_indices = np.tile(np.arange(len(cases)), (STEPS // 4 + len(cases) - 1) // max(len(cases), 1))[:STEPS // 4]
    rng_t.shuffle(theory_indices)
    targets = [_teacher_target(c, arm, repeat, seed) for c in cases]
    rows = [target[2] for target in targets]
    write_csv(out / "teacher_target_audit.csv", rows or [{"material": "", "observable_rank": 0, "reason": "measured_only_inner_fit"}])
    history, first_step = [], 0
    progress = out / "training_progress.pt"
    if progress.is_file():
        saved = torch.load(progress, map_location=library.device, weights_only=False)
        if saved.get("numerics_version") != NUMERICS_VERSION:
            raise ValueError(f"Physics progress predates the verified backward path: {progress}")
        first_step = saved["step"]
        model.load_state_dict(saved["state"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["metrics"]
    for step in range(first_step, STEPS):
        optimizer.zero_grad(set_to_none=True)
        batch = torch.as_tensor(batches[step], device=library.device)
        x, xm, donor, missing, y, ym, delta, dm = [t[batch] for t in tensors]
        observed_loss, count = measured_loss(model, x, xm, library, donor, missing, y, ym, delta, dm)
        if not torch.isfinite(observed_loss):
            raise FloatingPointError(f"Non-finite measured loss in fold {fold} at step {step + 1}")
        log = dict(step=step + 1, measured_loss=float(observed_loss.item()), matched_peaks=count,
                   numerics_version=NUMERICS_VERSION, device=library.device.type)
        if (step + 1) % 4 == 0 and len(cases):
            position = int(theory_indices[step // 4])
            current = cases[position]
            basis, target, audit = targets[position]
            _, derivative = _endpoint_prediction(model, current, library.device, seed)
            represented = derivative @ torch.as_tensor(basis, dtype=derivative.dtype, device=library.device)
            target = torch.as_tensor(target, dtype=derivative.dtype, device=library.device)
            scale = target.square().mean().sqrt().clamp_min(1) if target.numel() else 1.0
            teacher_loss = ((represented - target) / scale).square().mean() if target.numel() else derivative.sum() * 0
            if not torch.isfinite(teacher_loss):
                raise FloatingPointError(f"Non-finite teacher loss in fold {fold} at step {step + 1}")
            weight = 0.0 if arm == "none" else 0.025
            log.update(theory_material=current.identity, theory_rank=audit["observable_rank"],
                       theoretical_loss=float(teacher_loss.item()), theory_weight=weight)
            log.update(_gradient_step(observed_loss, weight * teacher_loss, params, pcgrad))
            if weight == 0 and log["theoretical_gradient_norm"] != 0:
                raise FloatingPointError(f"Nonzero gradient in inactive teacher in fold {fold} at step {step + 1}")
        else:
            observed_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append(log)
        if (step + 1) % 100 == 0:
            save_torch(progress, dict(step=step + 1, state=model.state_dict(), optimizer=optimizer.state_dict(),
                                     metrics=history, numerics_version=NUMERICS_VERSION))
            print(f"B {arm}/{pcgrad} replicate={repeat} fold={fold} step={step + 1}/{STEPS}", flush=True)
    save_torch(checkpoint, dict(transfer=model.transfer.state_dict(), fold=fold, seed=seed,
                               shift_mode="conditional", measured_steps=STEPS, train_ids=data.ids[indices].tolist(),
                               training_species=list(map(str, ordered_species)), theory_fit_ids=[case.identity for case in cases],
                               numerics_version=NUMERICS_VERSION))
    write_csv(out / "training.csv", history)
    return model.eval()


def load_transfer(path, device, expected_fold=None, expected_ids=None):
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get("numerics_version") != NUMERICS_VERSION or not all(
            torch.isfinite(value).all() for value in state["transfer"].values()):
        raise ValueError(f"Shift transfer predates the verified backward path or is non-finite: {path}")
    if (state["shift_mode"] != "conditional" or (expected_fold is not None and state["fold"] != expected_fold)
            or (expected_ids is not None and set(state["train_ids"]) != set(expected_ids))):
        raise ValueError(f"Shift transfer roster or mode mismatch: {path}")
    model = PhysicalShift().to(device)
    model.transfer.load_state_dict(state["transfer"], strict=True)
    return model.eval()


def _theory_score(model, cases, device, seed):
    rows = []
    with torch.inference_mode():
        for case in cases:
            raw, effective = teacher_information(case, "raw"), teacher_information(case, "schur")
            projection, rank = projector(effective)
            identity = np.eye(len(projection))
            reference = case.mode_jacobian
            visible_energy = np.linalg.norm(reference @ projection)
            invisible_energy = np.linalg.norm(reference @ (identity - projection))
            endpoints = case.endpoint_centers - case.centers
            for stress in (0.0, 1.0, 0.5, 2.0):
                shifts, derivative = _endpoint_prediction(model, case, device, seed, stress)
                fit = derivative.cpu().numpy()
                error = fit - reference
                endpoint_error = shifts.cpu().numpy() - endpoints
                ideal = teacher_information(case, "raw", stress)
                nuisance = teacher_information(case, "schur", stress)
                energies = energy_accounting(ideal, nuisance, case.raman_jacobian)
                rows.append(dict(material=case.identity, family=case.family, stress=stress, n_modes=len(case.centers),
                                 effective_rank=rank, raw_rank=projector(raw)[1],
                                 derivative_mae=float(np.mean(np.abs(error))),
                                 relative_error=float(np.linalg.norm(error) / max(np.linalg.norm(reference), 1e-12)),
                                 visible_relative_error=float(np.linalg.norm(error @ projection) / visible_energy) if visible_energy > 1e-12 else None,
                                 subthreshold_relative_error=float(np.linalg.norm(error @ (identity - projection)) / invisible_energy) if invisible_energy > 1e-12 else None,
                                 mode_shift_mae_cm=float(np.mean(np.abs(endpoint_error))),
                                 endpoints_outside_kernel=int(np.sum(np.abs(endpoints) > 8)),
                                 effective_energy=energies[0] if energies else None,
                                 nuisance_lost_energy=energies[1] if energies else None,
                                 unobserved_energy=energies[2] if energies else None))
    return rows


def _measured_score(data, ids, predictions, donor_metadata):
    y, ym = data.truth(ids)
    return [dict(sample_id=str(data.ids[row]), species=str(data.species[row]), fold=int(data.folds[row]),
                 **meta, **data.score(truth, mask, pred)) for row, truth, mask, pred, meta in
            zip(ids, y, ym, predictions, donor_metadata)]


def macro_measured(rows):
    by_species = defaultdict(list)
    for row in rows:
        by_species[row["species"]].append(row)
    grouped = []
    for species, group in sorted(by_species.items()):
        tp = sum(row["n_matched_peaks"] for row in group)
        npred = sum(row["n_pred_peaks"] for row in group)
        ntrue = sum(row["n_true_peaks"] for row in group)
        grouped.append(dict(species=species, rmse=float(np.mean([row["rmse"] for row in group])),
                            peak_f1=2 * tp / (npred + ntrue) if npred + ntrue else 1., fp=(npred - tp) / len(group),
                            recall=tp / ntrue if ntrue else None))
    summary = {}
    for key in ("rmse", "peak_f1", "fp", "recall"):
        values = [row[key] for row in grouped if row[key] is not None]
        summary[key] = float(np.mean(values)) if values else None
    return summary, grouped


def _macro_theory(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["family"]].append(row)
    return {key: float(np.mean([np.mean([row[key] for row in group]) for group in grouped.values()]))
            for key in ("relative_error", "mode_shift_mae_cm")} if grouped else {"relative_error": None, "mode_shift_mae_cm": None}


def _fold_dir(out, repeat, fold, total):
    return (out if total == 1 else out / f"repeat{repeat + 1}") / f"fold{fold}"


def run_physics(args):
    cell = (args.arm, args.pcgrad)
    if cell not in PHYSICS_CELLS:
        raise ValueError(f"Physics cell not pre-registered: {cell}")
    device = device_for_run()
    data = MeasuredData(args.bundle, raw_required=False)
    cases, held, provenance = build_crd_cases(args.bundle, args.seed)
    write_json(args.out / "crd_roster.json", provenance)
    repeats = PHYSICS_REPEATS[args.arm]
    folded = range(4) if args.fold is None else [args.fold]
    summary = []
    for repeat in range(repeats):
        aggregate_measured, aggregate_theory = [], []
        for fold in folded:
            fit = np.flatnonzero(data.folds != fold)
            assess = np.flatnonzero(data.folds == fold)
            library = FoldLibrary(data, fit, device)
            fold_dir = _fold_dir(args.out, repeat, fold, repeats)
            model = fit_shift_teacher(data, library, fit, cases, args.arm, args.pcgrad, repeat, args.seed, fold, fold_dir)
            pred, meta = predict_views(model, data, library, assess, (np.where(data.mask[assess], data.raw[assess], 0), data.mask[assess]))
            save_npz(fold_dir / "predictions.npz", sample_id=data.ids[assess], species=data.species[assess],
                     fold=data.folds[assess], raman_axis=RAMAN_AXIS, pred=pred)
            scored = _measured_score(data, assess, pred, meta)
            measured, groups = macro_measured(scored)
            write_csv(fold_dir / "measured_specimens.csv", scored)
            write_csv(fold_dir / "measured_species.csv", groups)
            theory = _theory_score(model, held, device, args.seed + 9721)
            write_csv(fold_dir / "held_family_scores.csv", theory or [{"reason": "too_few_independent_theory_families"}])
            aggregate_theory.extend(theory)
            aggregate_measured.extend(scored)
            write_json(fold_dir / "summary.json", dict(arm=args.arm, pcgrad=args.pcgrad, repeat=repeat + 1,
                         actual_shift_mode="conditional", measured_updates=STEPS, fold=fold,
                         numerics_version=NUMERICS_VERSION, device=device.type,
                         eval_species=len(groups), held_theory_families=len(provenance["held_families"]), **measured))
        measured, _ = macro_measured(aggregate_measured)
        for stress in (0.0, 0.5, 1.0, 2.0):
            theory_rows = [row for row in aggregate_theory if row["stress"] == stress]
            summary.append(dict(arm=args.arm, pcgrad=args.pcgrad, repeat=repeat + 1, stress=stress,
                                actual_shift_mode="conditional", n_measured_spectra=len(aggregate_measured),
                                numerics_version=NUMERICS_VERSION, device=device.type,
                                n_theory_families=len({row["family"] for row in theory_rows}),
                                n_theory_cases=len({row["material"] for row in theory_rows}),
                                **measured, **_macro_theory(theory_rows)))
    if repeats > 1:
        for stress in (0.0, 0.5, 1.0, 2.0):
            subset = [row for row in summary if row["stress"] == stress]
            pooled = dict(subset[0], repeat="mean_of_three")
            for key in ("rmse", "peak_f1", "fp", "recall", "relative_error", "mode_shift_mae_cm"):
                vals = [row[key] for row in subset if row[key] is not None]
                pooled[key] = float(np.mean(vals)) if vals else None
            summary.append(pooled)
    write_csv(args.out / "summary.csv", summary)


def run_observation(args):
    from specbridgex.b_observation import run_measured_windows, run_theory_windows

    if args.arm == "theory_window":
        run_theory_windows(args)
    elif args.arm == "measured_window":
        run_measured_windows(args)
    else:
        raise ValueError(f"Unknown observation arm: {args.arm}")


def smoke(args, batch_ids=None, a_transfer=None):
    """Reproduce a nonzero transferred shift on the real fold-zero batch."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    teacher = PhysicalShift().to(device).eval()
    if a_transfer is None:
        from specbridgex.a_model import Bridge

        transfer = Bridge("F3", None, args.config).to(device).eval().transfer
    else:
        transfer = a_transfer
    data = MeasuredData(args.bundle, raw_required=False)
    if batch_ids is None:
        batch = np.flatnonzero(data.folds != 0)[:8]
    else:
        lookup = {name: i for i, name in enumerate(data.ids)}
        batch = np.array([lookup[name] for name in batch_ids])
    library = FoldLibrary(data, np.flatnonzero(data.folds != 0), device)
    found = library.find_donors(data.raw[batch], data.mask[batch], data.species[batch])
    donor = torch.as_tensor(found[0], device=device)
    q = torch.as_tensor(normalize_visible(data.raw[batch], data.mask[batch]), device=device)
    qm = torch.as_tensor(data.mask[batch], device=device)
    with torch.no_grad():
        zero, _ = teacher.conditional(q, qm, library.ir_tensor[donor], library.mask_tensor[donor],
                                      library.centers[donor], library.peaks[donor], mode="conditional")
        teacher.transfer["shift_head"].shared_z.fill_(0.3125)
        explanation, true_shift = teacher.conditional(q, qm, library.ir_tensor[donor], library.mask_tensor[donor],
                                                       library.centers[donor], library.peaks[donor], mode="conditional")
        strict = transfer.load_state_dict(teacher.transfer.state_dict(), strict=True)
        enc, shift_head = transfer["encoder"], transfer["shift_head"]
        qtokens, rtokens = enc(q, qm), enc(library.ir_tensor[donor], library.mask_tensor[donor])
        features = shift_head.peak_features(qtokens, rtokens, library.centers[donor], library.peaks[donor])
        replay, checked = shift_head(features, library.peaks[donor], mode="conditional")
    selected = library.peaks[donor]
    if not selected.any():
        raise ValueError("Shared physics smoke requires one real observed donor peak")
    v = np.array([[1.0, 2.0], [2.0, -1.0], [0.5, 0.5]])
    z = np.zeros((3, 2))
    w = np.eye(2)
    visible = np.array([True, True, False])
    i0 = effective_info(v, None, NOISE**2, None, visible)
    i1 = effective_info(v, z, NOISE**2, np.ones(2), visible)
    risk_before = posterior_risk(v, w, z, visible)
    risk_after = posterior_risk(v, w, z, visible | np.zeros_like(visible))
    qualified = lambda obj: type(obj).__module__ + "." + type(obj).__name__
    c = args.config["queue"]
    return dict(encoder_classes=[qualified(transfer["encoder"]), qualified(teacher.transfer["encoder"])],
                shift_classes=[qualified(transfer["shift_head"]), qualified(teacher.transfer["shift_head"])],
                same_encoder_type=type(transfer["encoder"]) is type(teacher.transfer["encoder"]),
                same_shift_type=type(transfer["shift_head"]) is type(teacher.transfer["shift_head"]),
                strict_missing_keys=list(strict.missing_keys), strict_unexpected_keys=list(strict.unexpected_keys),
                transferred_tensors=len(transfer.state_dict()),
                controlled_teacher_shift_cm=float(true_shift[selected][0].item()), weight_replayed_shift_cm=float(checked[selected][0].item()),
                kernel_l1_difference=float((explanation - replay).abs().sum(2).max().item()),
                zero_nuisance_raw_schur_max_abs=float(np.max(np.abs(i0 - i1))), empty_window_risk_delta=risk_before - risk_after,
                zero_shift_kernel_mass_max_abs=float((zero.sum(dim=-1) - 1).abs().max().item()),
                zero_shift_noncentral_mass=float((zero.sum(-1) - zero[..., 4]).abs().max().item()),
                physics_cells=[f"{arm}/{pcgrad}" for arm, pcgrad in PHYSICS_CELLS],
                p0_flagships=c["p0_flagships"], p0_observation=c["p0_observation"], p0_surgery=c["p0_surgery"],
                p0_anchors=c["p0_anchors"], p0_cohort=[c["p0_cohort"]], p1_variants=c["p1_f3_variants"],
                p1_gate=c["p1_after"], sprint3_only=c["sprint3_only"])
