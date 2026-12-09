"""Historical retrieval and same-retrieval controls with per-direction held-out calibration."""

from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts import sbx_budget as budget
from scripts.sbx_launch import publish_npz, read_table, write_table
from .a_data import Cohort, fit_provenance, random_groups, read_npz
from .a_release import base_event_set, publish


MODELS = ("M3", "equal", "pure_donor", "preedit_context")
EMPTY = (np.zeros((0, 625)), np.zeros(0), np.zeros(0))


def historical_fit(bundle):
    path = bundle / "dec7work/verification/check_mixtures.py"
    spec = importlib.util.spec_from_file_location("sprint1_historical_m3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fit_weights


def align(data, block, rows):
    order = {s: i for i, s in enumerate(block["sample_id"])}
    if len(order) != len(block["sample_id"]) or not set(data.ids[rows]) <= order.keys():
        raise ValueError("Saved context does not cover the frozen specimen roster")
    idx = np.asarray([order[s] for s in data.ids[rows]])
    for name, source in (("species", data.species), ("fold", data.folds)):
        if not np.array_equal(block[name][idx], source[rows]):
            raise ValueError(f"Mismatched {name} for anchor context")
    if not np.array_equal(block["raman_axis"], data.axis):
        raise ValueError("Anchor grid changed")
    return idx


def species_mean(data, rows):
    spectra = []
    for sp in np.unique(data.species[rows]):
        r = rows[data.species[rows] == sp]
        count = data.mask[r].sum(0)
        spectra.append(np.divide(data.raman[r].sum(0), count, out=np.full(len(data.axis), np.nan), where=count > 0))
    prior = np.nanmean(spectra, axis=0)
    if not np.isfinite(prior).all():
        raise ValueError("Missing outer-training Raman mean support")
    return prior


def legacy_donor(data):
    source = data.kit / "evidence/stage0/predictions_0.000000.npz"
    block = read_npz(source)
    return block["ir_nearest"][align(data, block, np.arange(len(data.ids)))]


def historical_context(data, rows, prior, donor, groups=None):
    result = data.point_meta(rows)
    result.update(b=data.b[rows], mean=np.broadcast_to(prior, (len(rows), len(prior))),
                  preedit=donor[rows], top1=donor[rows])
    if groups is not None:
        result.update(crossfit_group=np.asarray([g for row in rows for g, subset in enumerate(groups) if row in subset]),
                      fit_species_json=np.asarray([fit_provenance(data, rows[~np.isin(rows, subset)])
                                                   for row in rows for subset in groups if row in subset]))
    return result


def components(data, block, rows, matched):
    order = align(data, block, rows)
    b, mean = block["b"][order], block["mean"][order]
    if not np.array_equal(b, data.b[rows]):
        raise ValueError("Anchor changed frozen B")
    if matched:
        # Null/unsupported Raman mass uses the matching unevaluated B draft in the band-context arm.
        mass = np.clip(block["preedit_mass"][order], 0., 1.)
        before_edit = block["preedit_weighted"][order] + (1. - mass) * b
        pure = np.where(block["top1_mask"][order], block["top1"][order], 0.)
    else:
        before_edit = pure = block["top1"][order]
    return np.stack([b, before_edit, mean], -1), pure, before_edit


def model_spectra(parts, pure, draft, coefficients):
    return {"M3": parts @ coefficients, "equal": (parts[..., 0] + draft) / 2,
            "pure_donor": pure, "preedit_context": draft}


def render(rows, beta, thresholds):
    events = [base_event_set(np.maximum(0., spectrum), beta) for spectrum in rows]
    return np.asarray([[publish(e, EMPTY, t)[0] for e in events] for t in thresholds], dtype=np.float32)


def fit_and_calibrate(data, rows, block, fit_weights, beta, score_half, matched):
    x, pure, draft = components(data, block, rows, matched)
    order = align(data, block, rows)
    groups = block["crossfit_group"][order]
    provenance = block["fit_species_json"][order]
    assembled = {name: np.empty(x.shape[:2], dtype=np.float32) for name in MODELS}
    for group in range(3):
        use = groups != group
        coef = fit_weights(x[use], data.raman[rows[use]], data.mask[rows[use]], data.species[rows[use]])
        current = model_spectra(x[~use], pure[~use], draft[~use], coef)
        for key, pred in current.items():
            assembled[key][~use] = pred
    chosen, scores = {}, {}
    score = data.score_fn()
    for name, rows_pred in assembled.items():
        spectra = render(rows_pred, beta, budget.GRID)
        proof = dict(data.point_meta(rows), crossfit_group=groups, fit_species_json=provenance,
                     raman=data.raman[rows], raman_mask=data.mask[rows], thresholds=np.asarray(budget.GRID), pred=spectra)
        budget.validate_adaptation(proof, {i: s for i, s in zip(data.ids[rows], data.species[rows])}, int(data.folds[rows[0]]))
        pairs, curves = [], []
        for threshold, pred in zip(budget.GRID, spectra):
            _, by_species, _ = score(proof["raman"], data.axis, proof["raman_mask"], data.ids[rows],
                                     data.species[rows], data.folds[rows], pred, {})
            fp, recall, defined = budget.exact_peak_means(by_species)
            pairs.append((fp, recall))
            curves.append(dict(score_half=score_half, threshold=threshold, adapt_fp_per_spectrum=float(fp),
                               adapt_recall=float(recall), adapt_n=len(rows), adapt_n_species=len(by_species),
                               adapt_n_true_peak_species=defined))
        chosen[name] = budget.choose_points(pairs, score_half), curves
        scores[name] = proof
    return chosen, scores


def run(args):
    from .flagship import compute_static

    data = Cohort(args.bundle, args.seed)
    fit_weights = historical_fit(args.bundle)
    matched = args.arm == "matched"
    if args.arm not in {"legacy", "matched"} or (matched and args.source_dir is None):
        raise ValueError("Specify legacy or a matched flagship context")
    static_keys = ["B", "B_G"] if not matched else []
    baseline = {"B": data.b, "B_G": data.bg}
    # The frozen whole-spectrum baselines retain their exact raw outputs.
    names = (*MODELS, *static_keys)
    donor = legacy_donor(data) if not matched else None
    outs = {key: np.empty_like(data.b) for key in names}
    result = {p: {key: np.empty_like(data.b) for key in names} for p in budget.POINTS}
    calibration_rows, weights_rows = [], []
    for fold in range(4):
        train, halves = data.fold(fold)
        prior = species_mean(data, train)
        source = args.source_dir / f"fold{fold}" if matched else None
        beta = np.load(source / "static_event_beta.npy", allow_pickle=False) if matched else compute_static(data, fold)
        blocks = read_npz(source / "context.npz") if matched else None
        all_decisions = {name: [] for name in MODELS}
        fold_dir = args.out / f"fold{fold}"
        for h, test in enumerate(halves):
            adapt = halves[1-h]
            if matched:
                adaptation = read_npz(source / "calibration" / f"context_half{h}.npz")
                heldout = blocks
            else:
                adaptation = historical_context(data, adapt, prior, donor, random_groups(data, adapt, 2026+7*fold+h))
                heldout = historical_context(data, test, prior, donor)
            points, cache = fit_and_calibrate(data, adapt, adaptation, fit_weights, beta, h, matched)
            for name in MODELS:
                all_decisions[name].append(points[name])
                publish_npz(fold_dir / name / f"calibration_half{h}.npz", cache[name])
                budget.write_once(fold_dir / name / f"frozen_half{h}.csv", points[name][0], budget.FIELDS)
            x_fit, _, _ = components(data, adaptation, adapt, matched)
            weights = fit_weights(x_fit, data.raman[adapt], data.mask[adapt], data.species[adapt])
            weights_rows.append(dict(fold=fold, score_half=h, B=weights[0], donor=weights[1], mean=weights[2]))
            values = model_spectra(*components(data, heldout, test, matched), weights)
            for name, spec in values.items():
                outs[name][test] = spec
                decisions = points[name][0]
                rendered = render(spec, beta, [r["threshold"] for r in decisions])
                for r, p in zip(decisions, rendered):
                    calibration_rows.append(dict(model=name, fold=fold, **r))
                    result[r["operating_point"]][name][test] = p
        for name, decisions in all_decisions.items():
            budget.freeze_fold(fold_dir / name / "thresholds.csv", decisions)
    for name, values in baseline.items():
        if name in outs:
            outs[name] = values
    for p in result:
        for k in static_keys:
            del result[p][k]
    scores = []
    for point, predictions in {"original": outs, **result}.items():
        target = args.out / point
        target.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve().parents[1] / "report/race_report.py"),
                   "--root", str(args.bundle / "dec07audit"), "--out", str(target)]
        for model, values in predictions.items():
            path = target / f"{model}.npz"
            publish_npz(path, dict(data.point_meta(np.arange(len(data.ids))), pred=values, missing_fraction=np.asarray(0.)))
            command += ["--model", f"{model}={path}"]
        subprocess.run(command, check=True)
        for row in read_table(target / "summary.csv"):
            name = row["model"]
            receipts = [c for c in calibration_rows if c["model"] == name and c["operating_point"] == point]
            cap = {"fp100": 1.0, "fp130": 1.3}.get(point)
            infeasible = sum(c["calibration_status"] == "infeasible" for c in receipts)
            exceeds = (float(row["fp_per_spectrum"]) > cap + 1e-12) if cap is not None else None
            scores.append(dict(operating_point=point, **row, adapt_infeasible_halves=infeasible,
                               scoring_over_budget=exceeds, budget_eligible=(cap is not None and not exceeds and not infeasible),
                               query_swap_status="not_applicable"))
    write_table(args.out / "summary.csv", list(scores[0]), scores)
    write_table(args.out / "thresholds.csv", list(calibration_rows[0]), calibration_rows)
    write_table(args.out / "m3_weights.csv", list(weights_rows[0]), weights_rows)


def smoke(args):
    from .flagship import compute_static

    data = Cohort(args.bundle, args.seed)
    train, halves = data.fold(0)
    beta = compute_static(data, 0)
    prior = species_mean(data, train)
    donor = legacy_donor(data)
    fit_weights = historical_fit(args.bundle)
    report = {}
    for h, test in enumerate(halves):
        keep = halves[1-h]
        groups = random_groups(data, keep, 2026+h)
        ad = historical_context(data, keep, prior, donor, groups)
        test_context = historical_context(data, test, prior, donor)
        def probe():
            decision, _ = fit_and_calibrate(data, keep, ad, fit_weights, beta, h, False)
            d, curve = decision["M3"]
            x, _, _ = components(data, ad, keep, False)
            coef = fit_weights(x, data.raman[keep], data.mask[keep], data.species[keep])
            sx, pure, draft = components(data, test_context, test, False)
            correct = render(model_spectra(sx, pure, draft, coef)["M3"], beta, [q["threshold"] for q in d])
            return [q["threshold"] for q in d], curve, correct
        base, curve, correct = probe()
        original = data.raman[test].copy()
        try:
            data.raman[test] = original + .137 * data.mask[test]
            altered, _, new = probe()
            first = float(np.abs(data.raman[test] - original).sum())
            data.raman[test] = original[::-1] + .271 * data.mask[test]
            swapped, _, other = probe()
            second = float(np.abs(data.raman[test] - original).sum())
        finally:
            data.raman[test] = original
        report[str(h)] = dict(adapt_species=sorted(set(data.species[keep])), score_species=sorted(set(data.species[test])),
            crossfit_heldout=[sorted(set(data.species[g])) for g in groups],
            crossfit_fit=[sorted(set(data.species[keep]) - set(data.species[g])) for g in groups],
            thresholds=base, thresholds_after_score_perturb=altered, thresholds_after_swap_truth_perturb=swapped,
            fp_curve=[v["adapt_fp_per_spectrum"] for v in curve], recall_curve=[v["adapt_recall"] for v in curve],
            heldout_target_change_l1=first, swapped_target_change_l1=second,
            frozen_correct_spectrum_maxdiff=float(max(np.abs(new-correct).max(), np.abs(other-correct).max())))
    fixture = [(Fraction(2), Fraction(0))] * len(budget.GRID)
    fixture[2] = (Fraction(13,10), Fraction(3,4))
    fixture[8] = (Fraction(1), Fraction(1,2))
    known = budget.choose_points(fixture, 0)
    if [x["threshold"] for x in known[1:]] != ["0.40", "0.10"]:
        raise AssertionError("Two real-cutoff fixture did not exercise distinct feasible decisions")
    return report
