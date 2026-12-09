"""Equal-cost one-window theoretical selection and blinded measured replay."""

from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from specbridgex.b_crd import build_crd_cases, DELTA, IR_AXIS, NOISE, RAMAN_AXIS
from specbridgex.b_measured import FoldLibrary, MeasuredData, normalize_visible, predict_views, visible_spans
from specbridgex.physics import device_for_run, fit_shift_teacher, load_transfer, macro_measured, save_npz, write_csv, write_json


FRACTIONS = (0.0, 0.1, 0.25, 0.4)
POINTS = 8
COSTS_WINDOW = (0.01, 0.03, 0.05)
COSTS_RAMAN = (0.10, 0.20, 0.30)
FEATURES = ("fraction", "coverage", "visible_std", "visible_roughness", "donor_distance", "donor_margin",
            "donor_disagreement", "donor_missing", "window_coordinate", "window_coordinate_squared",
            "nearest_visible_cm", "visible_neighbor_left", "visible_neighbor_right", "visible_neighbor_strength")


def hidden_view(native, fraction, seed_words):
    """Hide a continuous physical interval across consecutive native samples."""
    observed = np.flatnonzero(native)
    n = min(len(observed) - 1, int(np.floor(len(observed) * fraction + 0.5)))
    if n <= 0:
        return native.copy()
    rng = np.random.default_rng(np.random.SeedSequence(seed_words))
    start = int(rng.integers(0, len(observed) - n + 1))
    visible = native.copy()
    visible[observed[start]:observed[start + n - 1] + 1] = False
    return visible


def legal_windows(native, visible):
    """Tile native concealed spans with equal-cost windows, plus the last full block."""
    starts = []
    for lo, hi in visible_spans(native & ~visible):
        if hi - lo < POINTS:
            continue
        stride = list(range(lo, hi - POINTS + 1, POINTS))
        starts.extend(stride)
        if stride[-1] != hi - POINTS:
            starts.append(hi - POINTS)
    return np.asarray(starts, dtype=int)


def view(signal, visible):
    """Only the returned intensities and mask cross the selector boundary."""
    return np.where(visible, signal, 0).astype(np.float32), visible.copy()


def _mask_for_window(visible, window):
    after = visible.copy()
    if window is not None:
        after[window: window + POINTS] = True
    return after


def _fixed_candidate(candidates, target):
    return int(candidates[np.argmin(np.abs(candidates - target))]) if len(candidates) else None


def _pick_random(candidates, seed_words):
    return int(np.random.default_rng(np.random.SeedSequence(seed_words)).choice(candidates)) if len(candidates) else None


def _theory_risks(case, visible, candidates):
    v = DELTA * case.ir_jacobian
    w = DELTA * case.raman_jacobian / np.sqrt(len(RAMAN_AXIS))
    design = np.concatenate((v, case.nuisance), axis=1) / NOISE
    d, q = v.shape[1], case.nuisance.shape[1]
    base = design[visible].T @ design[visible]

    def risk(gram):
        # The augmented observed Gram matrix is additive by disjoint interval.
        # Rebuild the same joint marginal nuisance solve after adding each window.
        cross = gram[d:, :d]
        effective = gram[:d, :d] - cross.T @ cho_solve(cho_factor(np.eye(q) + gram[d:, d:]), cross)
        precision = np.eye(d) + (effective + effective.T) / 2
        return float(np.sum(w.T * cho_solve(cho_factor(precision), w.T)))

    current = risk(base)
    restored = {}
    for idx in candidates:
        block = design[idx:idx + POINTS]
        restored[int(idx)] = risk(base + block.T @ block)
    return current, restored


def run_theory_windows(args):
    train, held, provenance = build_crd_cases(args.bundle, args.seed)
    write_json(args.out / "crd_roster.json", provenance)
    native = np.ones(len(IR_AXIS), dtype=bool)
    rows, window_candidates, fixed_map = [], [], {}
    # Fixed coordinate is picked on fit families only. Held family labels never
    # contribute to this denominator or target.
    for frac_id, fraction in enumerate(FRACTIONS):
        fixed_gain = defaultdict(list)
        if fraction:
            for case in train:
                visible = hidden_view(native, fraction, [args.seed, int(case.source_record), frac_id, 774])
                starts = legal_windows(native, visible)
                before, restored = _theory_risks(case, visible, starts)
                for start, risk in restored.items():
                    fixed_gain[(start // POINTS) * POINTS].append((before - risk) / max(before, 1e-12))
        fixed_map[fraction] = max(sorted(fixed_gain), key=lambda start: np.mean(fixed_gain[start])) if fixed_gain else 0
    for case in held or train:
        for frac_id, fraction in enumerate(FRACTIONS):
            stamp = [args.seed, int(case.source_record), frac_id, 774]
            visible = hidden_view(native, fraction, stamp)
            candidates = legal_windows(native, visible)
            before, restored = _theory_risks(case, visible, candidates)
            chosen = dict(fixed=_fixed_candidate(candidates, fixed_map[fraction]),
                          random=_pick_random(candidates, stamp + [49]),
                          schur_gain=min(restored, key=restored.get) if restored else None)
            for start, risk in restored.items():
                window_candidates.append(dict(material=case.identity, family=case.family, fraction=fraction,
                                              start_cm=IR_AXIS[start], end_exclusive_cm=IR_AXIS[start] + 16,
                                              expected_gain=before - risk))
            for policy, start in chosen.items():
                final = before if start is None else restored[start]
                rows.append(dict(material=case.identity, family=case.family, split="held_family" if held else "structure_diagnostic",
                                 fraction=fraction, policy=policy, visible_points=int(visible.sum()),
                                 n_legal_windows=len(candidates), start_cm=IR_AXIS[start] if start is not None else None,
                                 observed_after_points=int(visible.sum()) + (POINTS if start is not None else 0),
                                 risk_before=before, risk_after=final, risk_decrease=before - final,
                                 cost_points=0 if start is None else POINTS))
    write_csv(args.out / "case_results.csv", rows)
    write_csv(args.out / "window_candidates.csv", window_candidates)
    summary = []
    for fraction in FRACTIONS:
        for policy in ("fixed", "random", "schur_gain"):
            cell = [row for row in rows if row["fraction"] == fraction and row["policy"] == policy]
            families = defaultdict(list)
            for row in cell:
                families[row["family"]].append(row)
            summary.append(dict(fraction=fraction, policy=policy, n_cases=len(cell), n_families=len(families),
                                eligible_cases=sum(bool(row["n_legal_windows"]) for row in cell),
                                macro_risk_decrease=float(np.mean([np.mean([x["risk_decrease"] for x in group]) for group in families.values()])),
                                fixed_target_cm=float(IR_AXIS[fixed_map[fraction]]) if fraction else None,
                                inference_scope="held chemical families" if held else "structure diagnostic"))
    write_csv(args.out / "summary.csv", summary)
    write_json(args.out / "protocol.json", dict(policy="Schur marginalized one-window risk", seed=args.seed, fractions=FRACTIONS,
               window="16 cm-1 half-open, eight points", noise="per-point one measurement SD .002",
               risk="Raman-grid Jacobian in standardized +/-0.005 material coordinate; normalize by grid length",
               candidate_grid="equal 8-point blocks in concealed native spans plus last full block"))


def _features(visible, meta, fraction, windows):
    values, mask = visible
    scaled = normalize_visible(values[None], mask[None])[0]
    positions = np.flatnonzero(mask)
    adjacent = mask[1:] & mask[:-1]
    common = [fraction, float(mask.mean()), float(scaled[mask].std()) if mask.any() else 0,
              float(np.abs(np.diff(scaled)[adjacent]).mean()) if adjacent.any() else 0,
              meta["distance"], meta["margin"], meta["spread"], float(meta["no_donor"])]
    rows = []
    for start in windows:
        center = float(start + (POINTS - 1) / 2)
        relative = center / (len(mask) - 1)
        left = positions[positions < center]
        right = positions[positions > center]
        nearest = np.min(np.abs(positions - center)) * 2 / 1000 if len(positions) else 1.
        sides = [0.0 if not len(left) else float(scaled[left[-1]]),
                 0.0 if not len(right) else float(scaled[right[0]])]
        local = positions[np.abs(positions - center) <= 32]
        rows.append([*common, relative, relative**2, nearest, *sides,
                     float(np.mean(scaled[local])) if len(local) else 0.])
    return np.asarray(rows).reshape(-1, len(FEATURES))


def _ridge(x, y):
    if len(x) == 0:
        raise ValueError("No legal training-only replay windows to fit the measured proxy")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = (x - mean[None]) / scale[None]
    intercept = float(np.mean(y))
    return dict(mean=mean, scale=scale, intercept=intercept,
                coef=np.linalg.solve(design.T @ design + np.eye(x.shape[1]), design.T @ (y - intercept)))


def _ridge_eval(model, features):
    return model["intercept"] + (((features - model["mean"][None]) / model["scale"][None]) @ model["coef"])


def _loss(scores):
    peak_f1 = scores["peak_f1"] if scores["peak_f1"] is not None else 1.0
    return 0.5 * scores["rmse"] + 0.5 * (1 - peak_f1)


def _split_species(data, fit, seed):
    groups = np.array_split(np.random.default_rng(seed).permutation(sorted(set(data.species[fit]))), 3)
    for index, group in enumerate(groups):
        held = np.isin(data.species[fit], group)
        yield index, fit[~held], fit[held]


def _windows_for(data, row, fraction, seed):
    frac_id = FRACTIONS.index(fraction)
    mask = hidden_view(data.mask[row], fraction, [seed, int(row), frac_id, 913])
    return mask, legal_windows(data.mask[row], mask)


def _fit_proxy(args, data, fold, fit, device, location):
    path = location / "proxy.npz"
    if path.is_file() and (location / "proxy_fit_roster.json").is_file():
        with np.load(path, allow_pickle=False) as saved:
            result = {name: {key: saved[f"{name}_{key}"] for key in ("mean", "scale", "coef", "intercept")}
                      for name in ("risk", "gain")}
            result["fixed"] = {float(fraction): int(start) for fraction, start in zip(saved["fixed_fractions"], saved["fixed_starts"])}
        return result
    x0, y0, x1, gain = [], [], [], []
    fixed_mean = defaultdict(list)
    ledger = []
    for inner, subtrain, hold in _split_species(data, fit, args.seed + fold):
        if set(data.species[subtrain]) & set(data.species[hold]):
            raise AssertionError("Measured one-window proxy cannot reuse fitting species as labels")
        inner_dir = location / f"inner{inner}"
        library = FoldLibrary(data, subtrain, device)
        predictor = fit_shift_teacher(data, library, subtrain, [], "none", "off", 0,
                                      args.seed + 1001 + inner, fold, inner_dir)
        ledger.append(dict(inner=inner, fit_species=sorted(set(data.species[subtrain])),
                           evaluated_species=sorted(set(data.species[hold]))))
        truth, truth_mask = data.truth(hold)
        for pos, row in enumerate(hold):
            for fraction in FRACTIONS:
                visible, starts = _windows_for(data, row, fraction, args.seed)
                current = view(data.raw[row], visible)
                preds, metadata = predict_views(predictor, data, library, [row], (current[0][None], visible[None]))
                before = _loss(data.score(truth[pos], truth_mask[pos], preds[0]))
                x0.append(_features(current, metadata[0], fraction, [0])[0])
                y0.append(before)
                if not len(starts):
                    continue
                # This simulation is on a held species of the current INNER
                # model, within the permitted outer training set.
                after = [view(data.raw[row], _mask_for_window(visible, start)) for start in starts]
                predicted, _ = predict_views(predictor, data, library, np.repeat(row, len(starts)),
                                             tuple(np.stack(v) for v in zip(*after)))
                rewards = [before - _loss(data.score(truth[pos], truth_mask[pos], pred)) for pred in predicted]
                x1.extend(_features(current, metadata[0], fraction, starts)); gain.extend(rewards)
                for start, value in zip(starts, rewards):
                    fixed_mean[(fraction, (int(start) // POINTS) * POINTS)].append(float(value))
    result = dict(risk=_ridge(np.stack(x0), np.asarray(y0)), gain=_ridge(np.stack(x1), np.asarray(gain)))
    result["fixed"] = {fraction: max(sorted(i for frac, i in fixed_mean if frac == fraction),
                                     key=lambda i: np.mean(fixed_mean[fraction, i]), default=0) for fraction in FRACTIONS}
    save_npz(path, **{f"{name}_{key}": value for name in ("risk", "gain") for key, value in result[name].items()},
             fixed_fractions=np.asarray(FRACTIONS), fixed_starts=np.array([result["fixed"][f] for f in FRACTIONS]))
    write_json(location / "proxy_fit_roster.json", dict(outer_fold=fold, inner_groups=ledger, feature_names=FEATURES,
               n_held_species=len(set(data.species[fit])), n_baseline_targets=len(x0), n_window_targets=len(x1),
               fit_raman_scope="outer training species only; predictions cross-fitted in three species groups",
               fixed_targets_cm={str(f): float(IR_AXIS[result["fixed"][f]]) for f in FRACTIONS}))
    return result


def choose_window(current_view, metadata, fraction, windows, proxy):
    """Rank using current visible intensities, frozen donor diagnostics and coordinates."""
    if not len(windows):
        return None, 0.
    scores = _ridge_eval(proxy, _features(current_view, metadata, fraction, windows))
    idx = int(np.argmax(scores))
    return int(windows[idx]), float(scores[idx])


def _ready_reference(source):
    deadline = time.monotonic() + float(os.environ.get("SBX_B_WAIT_SECONDS", "7200"))
    while not (source / "EVALUATED").is_file():
        if (source / "FAILED").exists():
            raise RuntimeError(f"Measured observation blocked by failed none/off: {source / 'FAILED'}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"Measured observation still waiting for frozen none/off: {source}")
        time.sleep(3)
    for fold in range(4):
        if not (source / f"fold{fold}/transfer.pt").is_file():
            raise FileNotFoundError(f"No validated transfer for outer fold {fold}: {source}")


def _actions(risk_before, risk_after, has_window):
    rows = []
    for wc in COSTS_WINDOW:
        for rc in COSTS_RAMAN:
            options = [(risk_before, "accept"), (rc, "send_raman")]
            if has_window:
                options.insert(1, (wc + risk_after, "reveal"))
            action = min(options, key=lambda pair: pair[0])[1]
            rows.append(dict(window_cost=wc, raman_cost=rc, action=action,
                             predicted_before_risk=risk_before, predicted_after_risk=risk_after))
    return rows


def _paired_policy_deltas(rows, seed):
    """Same specimen, same mask and same eight-point cost before species bootstrap."""
    results = []
    for fraction in FRACTIONS:
        table = {policy: {row["sample_id"]: row for row in rows if row["policy"] == policy
                          and float(row["fraction"]) == fraction and int(row["revealed_points"]) == POINTS}
                 for policy in ("learned", "fixed", "random")}
        for baseline in ("fixed", "random"):
            a, b = table["learned"], table[baseline]
            if a.keys() != b.keys():
                raise ValueError("Paired measured window policies changed query membership or point cost")
            grouped = defaultdict(list)
            for key in a:
                grouped[a[key]["species"]].append(a[key]["after_loss"] - b[key]["after_loss"])
            differences = np.array([np.mean(grouped[key]) for key in sorted(grouped)])
            if len(differences):
                rng = np.random.default_rng(seed)
                bootstrap = rng.choice(differences, size=(10000, len(differences)), replace=True).mean(axis=1)
                low, high = np.quantile(bootstrap, [0.025, 0.975])
            else:
                low = high = None
            results.append(dict(fraction=fraction, comparator=baseline, paired_specimens=len(a),
                                paired_species=len(differences), mean_species_delta=float(np.mean(differences)) if len(differences) else None,
                                bootstrap_lower=low, bootstrap_upper=high, equal_window_cost_points=POINTS if fraction else 0))
    return results


def run_measured_windows(args):
    device = device_for_run()
    data = MeasuredData(args.bundle, raw_required=True)
    source = args.source_dir or (Path(os.environ["SBX_OUT"]) / "B/none/off")
    prepared = {(i, fraction): _windows_for(data, i, fraction, args.seed)
                for fold in range(4) for i in np.flatnonzero(data.folds == fold) for fraction in FRACTIONS}
    write_csv(args.out / "prepared_windows.csv", [dict(sample_id=data.ids[i], fold=int(data.folds[i]),
              fraction=fraction, n_visible=int(mask.sum()), n_candidates=len(legal), starts_cm="|".join(map(str, IR_AXIS[legal])))
              for (i, fraction), (mask, legal) in prepared.items()])
    _ready_reference(source)

    # A completed fold may be safely replayed from its frozen predictions.
    all_rows, all_costs = [], []
    for fold in range(4):
        fold_dir = args.out / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fit, hold = (np.flatnonzero(data.folds != fold), np.flatnonzero(data.folds == fold))
        if not (fold_dir / "predictions.npz").is_file():
            reference = load_transfer(source / f"fold{fold}/transfer.pt", device, fold, data.ids[fit])
            proxy = _fit_proxy(args, data, fold, fit, device, fold_dir)
            library = FoldLibrary(data, fit, device)
            decisions, costs, before_spectra, after_spectra = [], [], [], []
            journal = fold_dir / "decisions_before_reveal.jsonl"
            with journal.open("w", encoding="utf-8", buffering=1) as stream:
                for i in hold:
                    for frac_id, fraction in enumerate(FRACTIONS):
                        visible, legal = prepared[i, fraction]
                        current = view(data.raw[i], visible)
                        initial, metadata = predict_views(reference, data, library, [i], (current[0][None], visible[None]))
                        info = metadata[0]
                        chosen, benefit = choose_window(current, info, fraction, legal, proxy["gain"])
                        # The selector sees no hidden signal or any query Raman. Verify the
                        # exact inference path on a copy with counterfactually replaced values.
                        alternate = data.raw[i].copy()
                        alternate[~visible] = -10000.
                        invariant = choose_window(view(alternate, visible), info, fraction, legal, proxy["gain"])
                        if invariant != (chosen, benefit):
                            raise AssertionError("An unrevealed IR value influenced the measured window")
                        ready = dict(fixed=_fixed_candidate(legal, proxy["fixed"][fraction]),
                                     random=_pick_random(legal, [args.seed, int(i), frac_id, 542]), learned=chosen)
                        risk = float(np.clip(_ridge_eval(proxy["risk"], _features(current, info, fraction, [0]))[0], 0, 1))
                        for policy, start in ready.items():
                            decision = dict(sample_id=str(data.ids[i]), species=str(data.species[i]), fold=fold,
                                            fraction=fraction, policy=policy, donor_before=info["donor"],
                                            n_initial_visible=int(visible.sum()), n_native=int(data.mask[i].sum()),
                                            n_legal_windows=len(legal), window_start_index=start,
                                            window_start_cm=float(IR_AXIS[start]) if start is not None else None,
                                            window_end_exclusive_cm=float(IR_AXIS[start] + 16) if start is not None else None,
                                            hidden_ir_probe_invariant=True)
                            local_g = (float(_ridge_eval(proxy["gain"], _features(current, info, fraction, [start]))[0])
                                       if start is not None else 0.)
                            actions = _actions(risk, float(np.clip(risk - local_g, 0, 1)), start is not None)
                            # Decisions and every action comparison are committed first.
                            stream.write(json.dumps({**decision, "actions": actions}, allow_nan=False) + "\n")
                            stream.flush()
                            if start is None:
                                pred, donor_after = initial, info["donor"]
                            else:
                                opened = _mask_for_window(visible, start)
                                if np.count_nonzero(opened & ~visible) != POINTS or np.any(opened & ~data.mask[i]):
                                    raise ValueError("Revealer can open exactly eight concealed, native points")
                                restored = view(data.raw[i], opened)
                                pred, new_info = predict_views(reference, data, library, [i], (restored[0][None], opened[None]))
                                donor_after = new_info[0]["donor"]
                            before_spectra.append(initial[0]); after_spectra.append(pred[0])
                            decisions.append(dict(**decision, donor_after=donor_after, revealed_points=0 if start is None else POINTS))
                            costs.extend(dict(row=len(decisions) - 1, **action) for action in actions)
            write_csv(fold_dir / "decisions.csv", decisions)
            write_csv(fold_dir / "actions.csv", costs)
            save_npz(fold_dir / "predictions.npz", sample_id=np.asarray([d["sample_id"] for d in decisions]),
                     species=np.asarray([d["species"] for d in decisions]), fold=np.repeat(fold, len(decisions)),
                     fraction=np.array([d["fraction"] for d in decisions]), policy=np.array([d["policy"] for d in decisions]),
                     raman_axis=RAMAN_AXIS, before=np.stack(before_spectra), after=np.stack(after_spectra))

        # The authorized outer-fold scorer opens Raman rows only after saving
        # a complete durable archive of predictions and their reveal decisions.
        lookup = {sid: i for i, sid in enumerate(data.ids)}
        with np.load(fold_dir / "predictions.npz", allow_pickle=False) as z:
            pred = {key: z[key] for key in z.files}
        with (fold_dir / "decisions.csv").open(encoding="utf-8", newline="") as stream:
            decisions = list(csv.DictReader(stream))
        expected = {str(data.ids[i]) for i in hold}
        if (set(pred["sample_id"]) != expected or len(decisions) != len(hold) * 4 * 3
                or any(row["sample_id"] != sid for row, sid in zip(decisions, pred["sample_id"]))):
            raise ValueError(f"Misaligned complete predictions and reveal decisions: {fold_dir}")
        y, ym = data.truth([lookup[sid] for sid in pred["sample_id"]])
        scores = []
        for row, truth, mask, before, after in zip(decisions, y, ym, pred["before"], pred["after"]):
            before_m, after_m = data.score(truth, mask, before), data.score(truth, mask, after)
            metrics = {f"before_{key}": value for key, value in before_m.items()}
            scores.append(dict(**row, **metrics, **after_m, before_loss=_loss(before_m), after_loss=_loss(after_m),
                               paired_loss_gain=_loss(before_m) - _loss(after_m)))
        with (fold_dir / "actions.csv").open(encoding="utf-8", newline="") as stream:
            actions = list(csv.DictReader(stream))
        for action in actions:
            row = scores[int(action["row"])]
            dispatched = action["action"] == "send_raman"
            revealed = action["action"] == "reveal"
            reconstruction_risk = None if dispatched else row["after_loss"] if revealed else row["before_loss"]
            cost = float(action["raman_cost"]) if dispatched else float(action["window_cost"]) if revealed else 0.
            all_costs.append(dict(sample_id=row["sample_id"], species=row["species"], fold=fold, fraction=row["fraction"],
                                  policy=row["policy"], **action, reconstruction_risk=reconstruction_risk,
                                  paid_cost=cost, total_loss=cost + (0. if reconstruction_risk is None else reconstruction_risk)))
        write_csv(fold_dir / "specimen_scores.csv", scores)
        all_rows.extend(scores)
    write_csv(args.out / "specimen_scores.csv", all_rows)
    write_csv(args.out / "cost_scores.csv", all_costs)
    summary, cost_summary = [], []
    for fraction in FRACTIONS:
        for policy in ("fixed", "random", "learned"):
            rows = [row for row in all_rows if float(row["fraction"]) == fraction and row["policy"] == policy]
            before = [dict(species=row["species"], **{k[len("before_"):]: v for k, v in row.items() if k.startswith("before_")}) for row in rows]
            metric0, _ = macro_measured(before)
            metric1, _ = macro_measured(rows)
            summary.append(dict(fraction=fraction, policy=policy, n_specimens=len(rows), n_species=len(set(r["species"] for r in rows)),
                                n_replayed=sum(int(row["revealed_points"]) == POINTS for row in rows),
                                mean_initial_coverage=float(np.mean([int(r["n_initial_visible"]) / int(r["n_native"]) for r in rows])),
                                mean_pair_loss_gain=float(np.mean([r["paired_loss_gain"] for r in rows])),
                                **{f"before_{k}": v for k, v in metric0.items()}, **{f"after_{k}": v for k, v in metric1.items()}))
            for wc in COSTS_WINDOW:
                for rc in COSTS_RAMAN:
                    cost_rows = [row for row in all_costs if float(row["fraction"]) == fraction and row["policy"] == policy
                                 and float(row["window_cost"]) == wc and float(row["raman_cost"]) == rc]
                    auto = [row["reconstruction_risk"] for row in cost_rows if row["reconstruction_risk"] is not None]
                    cost_summary.append(dict(fraction=fraction, policy=policy, window_cost=wc, raman_cost=rc,
                                             n_specimens=len(cost_rows), auto_coverage=len(auto) / len(cost_rows),
                                             conditional_risk=float(np.mean(auto)) if auto else None,
                                             measured_window_rate=float(np.mean([row["action"] == "reveal" for row in cost_rows])),
                                             raman_dispatch_rate=1 - len(auto) / len(cost_rows),
                                             mean_paid_cost=float(np.mean([row["paid_cost"] for row in cost_rows])),
                                             mean_total_loss=float(np.mean([row["total_loss"] for row in cost_rows]))))
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "cost_summary.csv", cost_summary)
    write_csv(args.out / "paired_policy_deltas.csv", _paired_policy_deltas(all_rows, args.seed))
    write_json(args.out / "protocol.json", dict(seed=args.seed, fractions=FRACTIONS, raw_source=data.raw_source,
               model="frozen none/off outer fold", order="hide; visible normalize and retrieve; record action; reveal at most eight points; re-predict; score only after freeze",
               supported_actions=["accept", "reveal", "send_raman"], second_send_after_reveal=False,
               independent_targets_accessed=False, candidate_grid="equal 8-point blocks in concealed native spans plus last full block"))
