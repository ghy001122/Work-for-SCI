"""Select raw050/fp100/fp130 using the opposite 11 adaptation species.

CLI (run before evaluating either score half):
  python scripts/sbx_budget.py --kit "$KIT" --assignments "$ASSIGNMENTS" \
      --fold 0 --input-dir fold0/calibration --out fold0/thresholds.csv

For score_half h, ONLY score_half{h}.npz is opened by calibrate_half. The truth
and predictions in it belong to adaptation half 1-h. Keys:
  sample_id[n], species[n], fold[n], crossfit_group[n] (int 0,1,2),
  fit_species_json[n] (Unicode JSON arrays: the actual species used to fit
  each row's local calibration/router/gate, excluding the whole held-out
  adaptation group; the 66 external shared-training species are not in this
  provenance column), raman_axis[625], raman[n,625], raman_mask[n,625] bool,
  thresholds[22] (text: '0.00','0.05',...,'1.00','ALL_OFF'),
  pred[22,n,625] (correct-query released spectra after full re-render+NMS).
Publish every candidate from the cached event scores and continuous floor of
the same cross-fit fit. ALL_OFF drops publishable events, keeps the floor.
Score only genuine OOF predictions. Record fitting provenance in the trainer.

Training code can call calibrate_half for each direction, then freeze_fold.
When predicting, load read_frozen(out)[(score_half, operating_point)], which
returns a float (release scores >= threshold) or the string 'ALL_OFF'.
Never pass the score-side targets or the counterfactual scores to a selector.
Changed sweeps use a new output directory; no predictions or thresholds are
selected by the reporting process.
"""
import argparse
import csv
import io
import json
import os
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

GRID = tuple("{:.2f}".format(i / 20) for i in range(21)) + ("ALL_OFF",)
POINTS = ("raw050", "fp100", "fp130")
FIELDS = ("score_half", "operating_point", "threshold", "calibration_status",
          "adapt_fp_per_spectrum", "adapt_recall")
CURVE_FIELDS = ("score_half", "threshold", "adapt_fp_per_spectrum", "adapt_recall",
                "adapt_n", "adapt_n_species", "adapt_n_true_peak_species")


def read_roster(assignments, fold):
    halves = {0: {}, 1: {}}
    with Path(assignments).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["fold"]) != fold:
                continue
            half = int(row["scored_half"])
            sid, species = row["sample_id"], row["species"]
            if half not in halves or not sid or not species or any(sid in h for h in halves.values()):
                raise ValueError("Invalid or duplicated assignment in the requested fold")
            halves[half][sid] = species
    species = [set(h.values()) for h in halves.values()]
    if [len(s) for s in species] != [11, 11] or species[0] & species[1]:
        raise ValueError("Expected two disjoint 11-species half-folds")
    return halves


def validate_adaptation(block, expected, fold):
    ids = block["sample_id"].astype(str)
    species = block["species"].astype(str)
    n = len(expected)
    if any(a.shape != (n,) for a in (ids, species, block["fold"], block["crossfit_group"], block["fit_species_json"])):
        raise ValueError("Adaptation vectors do not cover exactly this half")
    if set(ids) != set(expected) or any(expected[sid] != sp for sid, sp in zip(ids, species)):
        raise ValueError("Wrong adaptation IDs or species; inspect the score_half direction")
    if block["fold"].dtype.kind not in "iu" or not np.all(block["fold"] == fold):
        raise ValueError("Wrong outer fold")
    groups = block["crossfit_group"]
    if groups.dtype.kind not in "iu" or set(groups) != {0, 1, 2}:
        raise ValueError("Expected three non-empty adaptation cross-fit groups")
    if any(len(set(groups[species == sp])) != 1 for sp in set(species)):
        raise ValueError("A species crosses adaptation groups")
    all_species = set(species)
    for group in (0, 1, 2):
        valid_fit = all_species - set(species[groups == group])
        for raw in block["fit_species_json"][groups == group].astype(str):
            used = json.loads(raw)
            if not isinstance(used, list) or len(used) != len(valid_fit) or set(used) != valid_fit:
                raise ValueError("Recorded local model fit is inconsistent with the held-out group")
    axis = block["raman_axis"]
    y, mask, pred = (block[k] for k in ("raman", "raman_mask", "pred"))
    if not np.array_equal(axis, np.arange(180, 1430, 2)) or y.shape != (n, len(axis)):
        raise ValueError("Wrong Raman axis or target shape")
    if mask.dtype != np.bool_ or mask.shape != y.shape or not np.all(mask.any(axis=1)):
        raise ValueError("Invalid Raman scoring mask")
    if pred.shape != (len(GRID), n, len(axis)) or not np.all(np.isfinite(pred)):
        raise ValueError("Missing or non-finite re-rendered adaptation spectra")
    if tuple(block["thresholds"].astype(str)) != GRID or not np.all(np.isfinite(y[mask])):
        raise ValueError("Wrong threshold grid or invalid observed targets")
    return ids, species


def exact_peak_means(species_rows):
    # Exact ratios avoid rounding at FP=1.3; denominators match score_s0.score.
    fp = [Fraction(int(r["fp"]), int(r["n"])) for r in species_rows]
    recall = [Fraction(int(r["tp"]), int(r["tp"] + r["fn"])) for r in species_rows if r["tp"] + r["fn"]]
    if not recall:
        raise ValueError("No adaptation species with a true peak; recall is undefined")
    return sum(fp) / len(fp), sum(recall) / len(recall), len(recall)


def choose_points(measures, score_half):
    # measures are (exact FP/specimen, exact macro-recall) in GRID order.
    if len(measures) != len(GRID):
        raise ValueError("Incomplete threshold sweep")
    raw_index = GRID.index("0.50")
    choices = [("raw050", raw_index, "fixed")]
    for label, cap in (("fp100", Fraction(1)), ("fp130", Fraction(13, 10))):
        valid = [i for i, (fp, _) in enumerate(measures) if fp <= cap]
        if valid:
            selected = max(valid, key=lambda i: (measures[i][1], -measures[i][0], i))
            status = "feasible"
        else:
            selected = min(range(len(measures)), key=lambda i: (measures[i][0], -measures[i][1], -i))
            status = "infeasible"
        choices.append((label, selected, status))
    return [dict(score_half=score_half, operating_point=label, threshold=GRID[i],
                 calibration_status=status, adapt_fp_per_spectrum=float(measures[i][0]),
                 adapt_recall=float(measures[i][1])) for label, i, status in choices]


def calibrate_half(path, assignments, fold, score_half, score_fn):
    """Score full released spectra on this direction's adaptation labels only."""
    expected = read_roster(assignments, fold)[1 - score_half]
    with np.load(path, allow_pickle=False) as z:
        request = ("sample_id", "species", "fold", "crossfit_group", "fit_species_json",
                   "raman_axis", "raman", "raman_mask", "thresholds", "pred")
        block = {k: z[k] for k in request}
    ids, species = validate_adaptation(block, expected, fold)
    measures, curve = [], []
    for threshold, prediction in zip(GRID, block["pred"]):
        _, by_species, _ = score_fn(block["raman"], block["raman_axis"], block["raman_mask"],
                                    ids, species, block["fold"], prediction, {})
        fp, recall, n_defined = exact_peak_means(by_species)
        measures.append((fp, recall))
        curve.append(dict(score_half=score_half, threshold=threshold,
                          adapt_fp_per_spectrum=float(fp), adapt_recall=float(recall),
                          adapt_n=len(ids), adapt_n_species=len(by_species),
                          adapt_n_true_peak_species=n_defined))
    return choose_points(measures, score_half), curve


def write_once(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = io.StringIO(newline="")
    writer = csv.DictWriter(content, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = content.getvalue().encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False) as out:
        out.write(data)
        temp = Path(out.name)
    try:
        try:
            os.link(str(temp), str(path))
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError("A different frozen result already exists; use a fresh run directory")
    finally:
        temp.unlink()


def freeze_fold(out, half_results):
    """Freeze two sets of thresholds and the complete adaptation score curves."""
    results = list(half_results)
    rows = sorted((r for decisions, _ in results for r in decisions),
                  key=lambda r: (r["score_half"], POINTS.index(r["operating_point"])))
    if [(r["score_half"], r["operating_point"]) for r in rows] != [(h, p) for h in (0, 1) for p in POINTS]:
        raise ValueError("Expected three decisions for each of two directions")
    curve = sorted((r for _, sweep in results for r in sweep),
                   key=lambda r: (r["score_half"], GRID.index(r["threshold"])))
    if [(r["score_half"], r["threshold"]) for r in curve] != [(h, t) for h in (0, 1) for t in GRID]:
        raise ValueError("Missing adaptation sweep rows")
    write_once(Path(out).with_name("calibration_curve.csv"), curve, CURVE_FIELDS)
    write_once(out, rows, FIELDS)


def read_frozen(out):
    with Path(out).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {(h, p) for h in (0, 1) for p in POINTS}
    chosen = {}
    for r in rows:
        key = (int(r["score_half"]), r["operating_point"])
        t = r["threshold"]
        if key in chosen or key not in expected or t not in GRID or (key[1] == "raw050" and t != "0.50"):
            raise ValueError("Malformed frozen threshold record")
        chosen[key] = t if t == "ALL_OFF" else float(t)
    if set(chosen) != expected:
        raise ValueError("Incomplete frozen thresholds")
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kit", required=True, type=Path, help="Directory containing archived score_s0.py")
    p.add_argument("--assignments", required=True, type=Path)
    p.add_argument("--fold", required=True, choices=range(4), type=int)
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="foldN/thresholds.csv")
    a = p.parse_args()
    sys.path.insert(0, str(a.kit.resolve()))
    from score_s0 import score
    results = [calibrate_half(a.input_dir / ("score_half%d.npz" % h), a.assignments, a.fold, h, score)
               for h in (0, 1)]
    freeze_fold(a.out, results)


if __name__ == "__main__":
    main()
