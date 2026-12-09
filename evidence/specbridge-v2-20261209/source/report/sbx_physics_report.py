"""Pair the completed Sprint-1 physics cells by measured species and held CRD family.

Usage: python report/sbx_physics_report.py --grid-out RUN/B --out RUN/B-comparison --bundle FROZEN_INPUTS
The core report uses saved score tables. When supplied, the frozen bundle
enables a separate matched-FP diagnostic on the same 160 outer-fold spectra.
"""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


GRID = [("none", "off", 1)] + [(arm, pc, 3 if arm == "shuffled" else 1)
                              for arm in ("raw", "schur", "shuffled") for pc in ("off", "on")]
MEASURED = {"rmse": "down", "peak_f1": "up", "fp_per_specimen": "down", "peak_recall": "up",
            "match_position_mae_cm": "down"}
THEORY = {"mode_shift_mae_cm": "down", "relative_error": "down", "visible_relative_error": "down",
          "subthreshold_relative_error": "down", "effective_rank": None, "raw_rank": None,
          "effective_energy": None, "nuisance_lost_energy": None, "unobserved_energy": None}
NUMERICS_VERSION = "b_shift_cpu_aten_20261208"
AXIS = np.arange(180, 1430, 2)
FP_POINTS = {"fp100": 1.0, "fp130": 1.3}
TRUTH_PROMINENCE = 0.10


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def atomic(path, writer):
    pending = path.with_name(path.name + ".pending")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer(stream)
    pending.replace(path)


def csv_out(path, fields, rows):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    atomic(path, write)


def maybe_float(row, key):
    text = row.get(key, "")
    if not text:
        return None
    value = float(text)
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite {key} in saved evidence")
    return value


def measured_groups(rows):
    species = {}
    for row in rows:
        species.setdefault(row["species"], []).append(row)
    result = {}
    for name, group in species.items():
        tp = sum(int(row["n_matched_peaks"]) for row in group)
        true = sum(int(row["n_true_peaks"]) for row in group)
        pred = sum(int(row["n_pred_peaks"]) for row in group)
        position = sum((maybe_float(row, "peak_position_mae_cm") or 0) * int(row["n_matched_peaks"]) for row in group)
        result[name] = {
            "rmse": float(np.mean([float(row["rmse"]) for row in group])),
            "peak_f1": 2 * tp / (true + pred) if true + pred else 1.0,
            "fp_per_specimen": (pred - tp) / len(group),
            "peak_recall": tp / true if true else None,
            "match_position_mae_cm": position / tp if tp else None,
            "n_specimens": len(group),
        }
    return result


def theory_groups(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((float(row["stress"]), row["family"]), []).append(row)
    result = {}
    for (stress, family), group in grouped.items():
        output = {"n_cases": len({r["material"] for r in group}), "n_rows": len(group)}
        for key in THEORY:
            values = [maybe_float(row, key) for row in group]
            finite = [value for value in values if value is not None]
            output[key] = float(np.mean(finite)) if finite else None
        result.setdefault(stress, {})[family] = output
    return result


def label(key):
    arm, pc, replicate = key
    return f"{arm}/{pc}" + (f"/repeat{replicate}" if replicate else "/mean_of_three")


def fold_artifacts(root):
    for arm, pc, repeats in GRID:
        cell = root / arm / pc
        for repeat in range(1, repeats + 1):
            output = cell / f"repeat{repeat}" if repeats > 1 else cell
            for fold in range(4):
                yield (arm, pc, repeat), fold, output / f"fold{fold}"


def load_grid(root):
    grid = {}
    baseline_specimens = None
    baseline_theory = None
    baseline_roster = None
    for arm, pc, repetitions in GRID:
        cell = root / arm / pc
        receipt = json.loads((cell / "EVALUATED").read_text(encoding="utf-8"))
        if (receipt.get("arm"), receipt.get("pcgrad"), receipt.get("seed")) != (arm, pc, 2026):
            raise ValueError(f"Incomplete or wrong physics receipt: {cell}")
        roster = json.loads((cell / "crd_roster.json").read_text(encoding="utf-8"))
        if roster["historically_accepted"] != 43 or roster["historically_rank_deficient"] != 26:
            raise ValueError(f"Wrong historical CRD replay in {cell}")
        if baseline_roster is None:
            baseline_roster = roster
        elif baseline_roster["roster"] != roster["roster"]:
            raise ValueError(f"The chemistry/structure/contacts boundary changed in {cell}")
        repeats = []
        for replicate in range(1, repetitions + 1):
            measured, theory = [], []
            for fold in range(4):
                path = (cell / f"repeat{replicate}" if repetitions > 1 else cell) / f"fold{fold}"
                summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
                if (summary.get("fold"), summary.get("actual_shift_mode"), summary.get("measured_updates")) != (fold, "conditional", 400):
                    raise ValueError(f"Wrong fold, mode or training budget in {path}")
                if summary.get("numerics_version") != NUMERICS_VERSION:
                    raise ValueError(f"B fold requires the validated backward path: {path}")
                m = read_rows(path / "measured_specimens.csv")
                if len(m) != 40 or any(int(row["fold"]) != fold for row in m):
                    raise ValueError(f"Incomplete held-out measured specimens in {path}")
                t = read_rows(path / "held_family_scores.csv")
                measured.extend(m)
                theory.extend({**row, "fold": fold} for row in t if row.get("material"))
            identities = {(row["sample_id"], row["species"], row["fold"]) for row in measured}
            theory_identity = {(row["material"], row["family"], row["stress"], row["fold"]) for row in theory}
            if len(identities) != 160 or len({row["species"] for row in measured}) != 88:
                raise ValueError(f"Missing or duplicated official measured rows in {cell}")
            if len(theory_identity) != len(theory):
                raise ValueError(f"Duplicate held-family record in {cell}")
            if baseline_specimens is None:
                baseline_specimens, baseline_theory = identities, theory_identity
            elif identities != baseline_specimens or theory_identity != baseline_theory:
                raise ValueError(f"The paired specimen or theoretical roster changed in {cell}")
            grid[arm, pc, replicate] = dict(measured=measured_groups(measured), theory=theory_groups(theory))
            repeats.append(grid[arm, pc, replicate])
        if repetitions > 1:
            def average(values):
                records = {}
                for key in values[0]:
                    records[key] = {metric: (float(np.nanmean([rec[key][metric] if rec[key][metric] is not None else np.nan
                                                            for rec in values])) if any(rec[key][metric] is not None for rec in values) else None)
                                    for metric in values[0][key]}
                return records
            grid[arm, pc, 0] = dict(measured=average([r["measured"] for r in repeats]),
                                   theory={stress: average([r["theory"][stress] for r in repeats]) for stress in repeats[0]["theory"]})
    return grid, baseline_roster


def contrast(left, right, edges):
    if left.keys() != right.keys():
        raise ValueError("Paired groups do not align")
    for metric, direction in edges.items():
        differences, a, b = [], [], []
        for key in sorted(left):
            x, y = left[key][metric], right[key][metric]
            if x is None or y is None:
                continue
            a.append(x); b.append(y); differences.append(x - y)
        n = len(differences)
        mean = float(np.mean(differences)) if n else None
        low = high = None
        if n >= 2:
            boot = np.random.default_rng(2026).choice(differences, size=(10000, n), replace=True).mean(1)
            low, high = map(float, np.quantile(boot, [0.025, 0.975]))
        yield dict(metric=metric, direction=direction, paired_groups=n, cell_mean=float(np.mean(a)) if n else None,
                   baseline_mean=float(np.mean(b)) if n else None, mean_difference=mean, bootstrap_lower=low,
                   bootstrap_upper=high, advance_point=(mean < 0 if direction == "down" else mean > 0)
                   if direction and mean is not None else None)


def gradient_diagnostics(root, out):
    rows = []
    for cell, fold, path in fold_artifacts(root):
        history = read_rows(path / "training.csv")
        if [int(r["step"]) for r in history] != list(range(1, 401)):
            raise ValueError(f"Physics step ledger does not cover the locked 400 updates: {path}")
        joint = history[3::4]
        if len(joint) != 100 or any(not r["theory_material"] for r in joint):
            raise ValueError(f"Physics joint step ledger is incomplete: {path}")
        actual = {r["numerics_version"] for r in history}
        if actual != {NUMERICS_VERSION}:
            raise ValueError(f"Unverified gradient ledger: {path}")
        left = [maybe_float(r, "measured_gradient_norm") for r in joint]
        right = [maybe_float(r, "theoretical_gradient_norm") for r in joint]
        cosine = [maybe_float(r, "gradient_cosine") for r in joint]
        if any(a is None or b is None for a, b in zip(left, right)):
            raise ValueError(f"Missing recorded norms in {path}")
        if cell[0] == "none" and any(right):
            raise ValueError(f"The none/off negative control has a nonzero teacher gradient in {path}")
        if any((c is None) != (a == 0 or b == 0) for a, b, c in zip(left, right, cosine)):
            raise ValueError(f"Gradient cosine must be undefined exactly for a zero norm in {path}")
        audit = read_rows(path / "teacher_target_audit.csv")
        max_delta = max(maybe_float(r, "directional_norm_delta") for r in audit)
        if max_delta > 1e-8:
            raise ValueError(f"Teacher norm preservation failed in {path}")
        row = dict(cell=label(cell), fold=fold, device=history[0]["device"], teacher_steps=len(joint),
                   nonzero_teacher_steps=sum(x > 0 for x in right), conflicting_steps=sum(c < 0 for c in cosine if c is not None),
                   projected_steps=sum(r["projected_conflict"] == "True" for r in joint),
                   matched_peak_visits=sum(int(r["matched_peaks"]) for r in history),
                   max_teacher_directional_norm_delta=max_delta)
        for stage, step in (("first", 0), ("middle", 49), ("last", 99)):
            row.update({f"{stage}_step": joint[step]["step"], f"{stage}_measured_norm": left[step],
                        f"{stage}_theory_norm": right[step], f"{stage}_cosine": cosine[step]})
        rows.append(row)
    csv_out(out / "training_diagnostics.csv", list(rows[0]), rows)


def fixed_spectra_peak_counts(metrics, truth, mask, prediction, choices):
    spans = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    segments = [(a, b, metrics._peak_centres(truth[a:b], AXIS[a:b], TRUTH_PROMINENCE, 8.0)) for a, b in spans]
    n_true = sum(len(peaks) for _, _, peaks in segments)
    out = []
    for threshold in choices:
        tp = fp = 0
        if threshold != "ALL_OFF":
            for a, b, truth_peaks in segments:
                proposed = metrics._peak_centres(prediction[a:b], AXIS[a:b], float(threshold), 8.0)
                matched = len(metrics._match_offsets(truth_peaks, proposed, 8.0))
                tp += matched
                fp += len(proposed) - matched
        out.append(dict(tp=tp, fn=n_true - tp, fp=fp))
    return out


def peak_groups(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault(row["species"], dict(tp=0, fp=0, fn=0, n=0))
        for name in ("tp", "fp", "fn"):
            group[name] += row[name]
        group["n"] += 1
    return groups


def budget_inputs(bundle):
    kit = bundle / "dec07audit/work/s0-v32-20261202/SpectroGen_S0"
    assignments = bundle / "dec07audit/runs/autodl/s1-r1-seed2026-20261202/first_round/assignments.csv"
    spec = importlib.util.spec_from_file_location("frozen_sbx_reference_metrics", kit / "reference_metrics.py")
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load the frozen reference peak matcher")
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    with np.load(kit / "train_with_source_params.npz", allow_pickle=False) as saved:
        ids, sp, folds, axis, split = (saved[k] for k in ("sample_id", "species", "fold", "raman_axis", "split"))
    if len(ids) != 160 or len(set(ids)) != 160 or len(set(sp)) != 88 or not (split == "train").all() or not np.array_equal(axis, AXIS):
        raise ValueError("Matched-FP reporting requires the frozen 160 training rows and the 625-point axis")
    y = np.load(bundle / "raman_train.npy", mmap_mode="r", allow_pickle=False)
    mask = np.load(bundle / "raman_mask_train.npy", mmap_mode="r", allow_pickle=False)
    if (y.shape, mask.shape) != ((len(ids), len(AXIS)),) * 2 or mask.dtype.kind != "b":
        raise ValueError("Wrong frozen Raman truth shape or mask dtype")
    return assignments, metrics, dict(zip(ids, zip(range(len(ids)), sp, folds))), y, mask


def read_fold_predictions(path, fold, roster):
    with np.load(path / "predictions.npz", allow_pickle=False) as z:
        ids, species, axes, outer, prediction = (z[k] for k in ("sample_id", "species", "raman_axis", "fold", "pred"))
    if (ids.shape != (40,) or species.shape != ids.shape or outer.shape != ids.shape or
            len(set(ids)) != 40 or set(ids) != set(roster) or
            any(roster[sid] != sp for sid, sp in zip(ids, species)) or not np.all(outer == fold) or
            not np.array_equal(axes, AXIS) or prediction.shape != (40, len(AXIS)) or not np.isfinite(prediction).all()):
        raise ValueError(f"Wrong roster, axis or non-finite frozen spectra in {path}")
    return dict(zip(ids, prediction))


def matched_budget_report(root, out, bundle):
    # Import the same exact-rational budget comparisons and tie-breaker as the A release suite.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.sbx_budget import GRID as THRESHOLDS, choose_points, exact_peak_means, read_roster, write_once

    assignments, metrics, identities, y, mask = budget_inputs(bundle)
    all_rows, threshold_rows = [], []
    halves = {f: read_roster(assignments, f) for f in range(4)}

    def inspect(sid, forecast, thresholds):
        index, sp, _ = identities[sid]
        truth, observed = y[index], mask[index]
        if not observed.any() or not np.isfinite(truth[observed]).all():
            raise ValueError(f"Frozen Raman truth is invalid for {sid}")
        return [dict(species=sp, **counts) for counts in fixed_spectra_peak_counts(metrics, truth, observed, forecast, thresholds)]

    for cell, fold, path in fold_artifacts(root):
        forecast = read_fold_predictions(path, fold, {**halves[fold][0], **halves[fold][1]})
        for half in (0, 1):
            fit, assess = halves[fold][1 - half], halves[fold][half]
            if any(identities[sid][1:] != (sp, fold) for sid, sp in list(fit.items()) + list(assess.items())):
                raise ValueError(f"Frozen fold identity mismatch: {path}")
            names = np.array(sorted(set(fit.values())))
            # The B model is fully fitted on the other 66 species. Each of these
            # three adaptation subgroups already has held-species predictions.
            groups = np.array_split(np.random.default_rng(2026 + 1009 * fold + 203 + half).permutation(names), 3)
            ids = [[sid for sid in sorted(fit) if fit[sid] in group] for group in groups]
            by_id = {sid: inspect(sid, forecast[sid], THRESHOLDS) for group in ids for sid in group}
            adapt = [exact_peak_means(peak_groups(rows).values())[:2] for rows in zip(*by_id.values())]
            thresholds = [r for r in choose_points(adapt, half) if r["operating_point"] in FP_POINTS]
            frozen = [dict(cell=label(cell), fold=fold, **r,
                           adapt_group0="|".join(groups[0]), adapt_group1="|".join(groups[1]), adapt_group2="|".join(groups[2]),
                           adapt_specimens=len(fit)) for r in thresholds]
            threshold_rows.extend(frozen)

    write_once(out / "fp_budget_thresholds.csv", threshold_rows, list(threshold_rows[0]))
    lookup = {(r["cell"], r["fold"], r["score_half"], r["operating_point"]): r for r in threshold_rows}
    half_rows, summary, differences = [], [], []
    pooled = {}
    for cell, fold, path in fold_artifacts(root):
        name = label(cell)
        forecast = read_fold_predictions(path, fold, {**halves[fold][0], **halves[fold][1]})
        for half, assess in halves[fold].items():
            thresholds = [lookup[name, fold, half, point]["threshold"] for point in FP_POINTS]
            by_id = {sid: inspect(sid, forecast[sid], thresholds) for sid in sorted(assess)}
            for i, (point, cap) in enumerate(FP_POINTS.items()):
                rows = [dict(cell=name, operating_point=point, fold=fold, score_half=half, sample_id=sid,
                             threshold=thresholds[i], **counts[i]) for sid, counts in by_id.items()]
                all_rows.extend(rows)
                pooled.setdefault((name, point), []).extend(rows)
                actual_fp, recall, defined = exact_peak_means(peak_groups(rows).values())
                half_rows.append(dict(cell=name, operating_point=point, fold=fold, score_half=half, nominal_fp=cap,
                                      actual_fp=float(actual_fp), macro_recall=float(recall), n_recall_species=defined,
                                      overspend=float(actual_fp) > cap, n_specimens=len(rows)))

    grouped = {}
    summaries = {}
    for (name, point), rows in pooled.items():
        by_species = peak_groups(rows)
        if len(rows) != 160 or len(by_species) != 88:
            raise ValueError(f"Missing paired budget measurements in {name}/{point}")
        actual_fp, recall, defined = exact_peak_means(by_species.values())
        cap = FP_POINTS[point]
        misses = sum(r["overspend"] for r in half_rows if (r["cell"], r["operating_point"]) == (name, point))
        infeasible = sum(r["calibration_status"] == "infeasible" for r in threshold_rows
                         if (r["cell"], r["operating_point"]) == (name, point))
        summaries[name, point] = dict(cell=name, operating_point=point, nominal_fp=cap, actual_fp=float(actual_fp),
                                      macro_recall=float(recall), n_species=88, n_recall_species=defined,
                                      adapt_infeasible_halves=infeasible, overspent_halves=misses,
                                      score_budget_met=float(actual_fp) <= cap, scoring_halves=8, repeats=1)
        grouped[name, point] = {sp: dict(peak_recall=x["tp"] / (x["tp"] + x["fn"]) if x["tp"] + x["fn"] else None,
                                         fp_per_specimen=x["fp"] / x["n"]) for sp, x in by_species.items()}
    for pc in ("off", "on"):
        for point in FP_POINTS:
            parts = [(label(("shuffled", pc, repeat)), point) for repeat in (1, 2, 3)]
            base_rows = [summaries[k] for k in parts]
            name = label(("shuffled", pc, 0))
            summaries[name, point] = dict(base_rows[0], cell=name, repeats=3,
                                          actual_fp=float(np.mean([r["actual_fp"] for r in base_rows])),
                                          macro_recall=float(np.mean([r["macro_recall"] for r in base_rows])),
                                          adapt_infeasible_halves=sum(r["adapt_infeasible_halves"] for r in base_rows),
                                          overspent_halves=sum(r["overspent_halves"] for r in base_rows), scoring_halves=24,
                                          score_budget_met=all(r["score_budget_met"] for r in base_rows))
            groups = [grouped[k] for k in parts]
            grouped[name, point] = {}
            for sp in groups[0]:
                values = [group[sp] for group in groups]
                fp = float(np.mean([r["fp_per_specimen"] for r in values]))
                rec = [r["peak_recall"] for r in values if r["peak_recall"] is not None]
                grouped[name, point][sp] = dict(fp_per_specimen=fp, peak_recall=float(np.mean(rec)) if rec else None)

    baseline = label(("none", "off", 1))
    for name, point in grouped:
        if name == baseline:
            continue
        arm, pc, _ = name.split("/")
        references = [baseline]
        if arm in ("raw", "schur"):
            references.extend(label(("shuffled", pc, repeat)) for repeat in (0, 1, 2, 3))
        if arm == "schur":
            references.append(label(("raw", pc, 1)))
        for reference in references:
            differences.extend(dict(cell=name, baseline=reference, operating_point=point,
                                    both_score_budgets_met=summaries[name, point]["score_budget_met"] and
                                                           summaries[reference, point]["score_budget_met"], **row)
                               for row in contrast(grouped[name, point], grouped[reference, point],
                                                   {"peak_recall": "up", "fp_per_specimen": "down"}))
    for file, table in (("fp_budget_specimens.csv", all_rows), ("fp_budget_score_halves.csv", half_rows),
                        ("fp_budget_summary.csv", list(summaries.values())), ("fp_budget_paired_effects.csv", differences)):
        csv_out(out / file, list(table[0]), table)
    atomic(out / "fp_budget_scope.json", lambda stream: json.dump(dict(
        scope="fixed-spectrum peak detection diagnostic for lane B; no re-rendering or model adaptation",
        adaptation="three held subgroups of the opposite 11 frozen species; B weights fitted solely on the other 66",
        release="no birth release probabilities in B; nominal methods tune detector prominence only",
        fixed_truth_prominence=TRUTH_PROMINENCE, detector_prominences=THRESHOLDS, seed=2026,
        gate="candidate and comparator must both meet the nominal held-out macro FP cap before claiming budgeted recall",
        scheduling_scope="separate from A raw050/fp100/fp130 adjudication and P0 readiness",
        split="160 train-pool specimens across four species-isolated outer folds; independent Raman not read"), stream, indent=2))


def build_report(root, out, bundle=None):
    grid, roster = load_grid(root)
    out.mkdir(parents=True, exist_ok=True)
    comparisons = []
    for candidate in grid:
        if candidate != ("none", "off", 1):
            comparisons.append((candidate, ("none", "off", 1)))
        arm, pc, _ = candidate
        if arm == "schur":
            comparisons.append((candidate, ("raw", pc, 1)))
        if arm in ("raw", "schur"):
            comparisons.extend((candidate, ("shuffled", pc, pseudo)) for pseudo in range(4))
        if pc == "on":
            comparisons.append((candidate, (arm, "off", candidate[2])))
    paired, species_rows, family_rows = [], [], []
    for key, result in grid.items():
        species_rows.extend(dict(cell=label(key), species=species, **measures) for species, measures in result["measured"].items())
        family_rows.extend(dict(cell=label(key), stress=stress, family=family, **measures)
                           for stress, groups in result["theory"].items() for family, measures in groups.items())
    for a, b in comparisons:
        paired.extend(dict(cell=label(a), baseline=label(b), unit="species", stress=None, **row)
                      for row in contrast(grid[a]["measured"], grid[b]["measured"], MEASURED))
        for stress, group in grid[a]["theory"].items():
            paired.extend(dict(cell=label(a), baseline=label(b), unit="held_element_system", stress=stress, **row)
                          for row in contrast(group, grid[b]["theory"][stress], THEORY))
    csv_out(out / "paired_effects.csv", ["cell", "baseline", "unit", "stress", "metric", "direction", "paired_groups",
            "cell_mean", "baseline_mean", "mean_difference", "bootstrap_lower", "bootstrap_upper", "advance_point"], paired)
    csv_out(out / "measured_unit_scores.csv", ["cell", "species", *MEASURED, "n_specimens"], species_rows)
    csv_out(out / "theory_unit_scores.csv", ["cell", "stress", "family", "n_cases", "n_rows", *THEORY], family_rows)
    verdicts = []
    for arm in ("raw", "schur"):
        for pc in ("off", "on"):
            actual = label((arm, pc, 1))
            baselines = ["none/off/repeat1", *[label(("shuffled", pc, repeat)) for repeat in (1, 2, 3)]]
            requirements = {(baseline, "species", None, metric) for baseline in baselines for metric in ("rmse", "peak_f1")}
            requirements |= {(baseline, "held_element_system", 0.0, "mode_shift_mae_cm") for baseline in baselines}
            if arm == "schur":
                requirements.add((label(("raw", pc, 1)), "held_element_system", 1.0, "mode_shift_mae_cm"))
            data = {(row["baseline"], row["unit"], row["stress"], row["metric"]): row for row in paired if row["cell"] == actual}
            unavailable = sorted(str(req) for req in requirements if req not in data or data[req]["advance_point"] is None)
            direction_missed = sorted(str(req) for req in requirements if req in data and data[req]["advance_point"] is False)
            verdicts.append(dict(cell=actual, preliminary_direction=(not unavailable and not direction_missed),
                                 unavailable=unavailable, direction_missed=direction_missed))
    atomic(out / "evidence_scope.json", lambda stream: json.dump(dict(
        seed=2026, measured_scope="88 frozen training species evaluated across outer folds; no independent confirmation",
        theory_scope="held-out exact element systems, paired at case/fold before averaging element-system units",
        theory_families=roster["held_families"], reported_stress_scales=[0.0, 0.5, 1.0, 2.0],
        crd_admission=dict(parsed_records=roster["parsed_records"], historical_accepted=roster["historically_accepted"],
                           historical_rank_deficient=roster["historically_rank_deficient"],
                           admitted_cases=roster["accepted_cases"], exact_element_system_count=roster["accepted_families"],
                           grouping=roster["grouping"]),
        admission_scope="archival identifier and exact element-system exclusion plus rounded spectral duplicate check; near-isostructure clearance unverified",
        resampling="10000 paired draws of species or held exact element system; no sample/fold pseudoreplicates",
        fp_budget_diagnostic=bool(bundle),
        interpretation="exploratory 95% percentile intervals; positive point-direction gate does not establish teacher causality",
        verdicts=verdicts), stream, indent=2, allow_nan=False))
    gradient_diagnostics(root, out)
    if bundle is not None:
        matched_budget_report(root, out, bundle)
    return verdicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, help="Frozen Sprint 1 train-only inputs for the matched-FP diagnostic")
    args = parser.parse_args()
    print(json.dumps(build_report(args.grid_out, args.out, args.bundle), indent=2))


if __name__ == "__main__":
    main()
