"""Replay the frozen Sprint 1 theory windows with one IR-only rank comparator.

Set SBX_CRD_PREFIX to the same cached official CRD prefix used for the original
theory run. The output is supplementary and leaves that run intact.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from specbridgex.b_crd import DELTA, IR_AXIS, NOISE, build_crd_cases, effective_info, projector
from specbridgex.b_observation import (FRACTIONS, POINTS, _fixed_candidate, _pick_random, _theory_risks,
                                      hidden_view, legal_windows)
from specbridgex.physics import write_csv, write_json


SEED = 2026
EIGENVALUE_CUTOFF = 1.0
ORIGINAL_POLICIES = ("fixed", "random", "schur_gain")
POLICIES = (*ORIGINAL_POLICIES, "ir_rank")
START_INDEX = {float(cm): index for index, cm in enumerate(IR_AXIS)}


def csv_index(path, key):
    table = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            identifier = key(row)
            if identifier in table:
                raise ValueError(f"Duplicate frozen row {identifier} in {path}")
            table[identifier] = row
    return table


def check_number(saved, expected, key, *, rel_tol=1e-9, abs_tol=2e-15):
    original, replayed = float(saved), float(expected)
    if not (math.isfinite(original) and math.isfinite(replayed) and
            math.isclose(original, replayed, rel_tol=rel_tol, abs_tol=abs_tol)):
        raise ValueError(f"Frozen theory-window value changed at {key}: {saved} versus {expected}")


def rank_windows(ir_jacobian, nuisance, mask, candidates):
    """Choose greatest effective hard-rank increase, then lowest start coordinate."""
    v = DELTA * ir_jacobian
    nuisance_precision = np.ones(nuisance.shape[1])

    def rank(observed):
        info = effective_info(v, nuisance, NOISE**2, nuisance_precision, observed)
        return projector(info, EIGENVALUE_CUTOFF)[1]

    before = rank(mask)
    ranks = {}
    for start in candidates:
        opened = mask.copy()
        opened[start:start + POINTS] = True
        ranks[int(start)] = rank(opened)
    selected = max(ranks, key=lambda start: (ranks[start] - before, -start)) if ranks else None
    return before, ranks, selected


def load_frozen(directory, provenance):
    def read_json(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    receipt = read_json("EVALUATED")
    if (receipt.get("protocol"), receipt.get("task"), receipt.get("arm"), receipt.get("seed")) != (
            "specbridgex-sprint1-v2", "observation", "theory_window", SEED):
        raise ValueError("The source is not the completed frozen theory-window run")
    protocol = read_json("protocol.json")
    if protocol["seed"] != SEED or tuple(protocol["fractions"]) != FRACTIONS or protocol["window"] != "16 cm-1 half-open, eight points":
        raise ValueError("The source uses a different seed, coverage or window cost")
    source_roster = read_json("crd_roster.json")
    for key in ("parsed_records", "historically_accepted", "historically_rank_deficient", "accepted_cases",
                "accepted_families", "held_families", "grouping"):
        if source_roster[key] != provenance[key]:
            raise ValueError(f"Frozen CRD roster differs on {key}")
    numerical = ("historical_invisible", "analytic_fd_max_error")
    if len(source_roster["roster"]) != len(provenance["roster"]):
        raise ValueError("Frozen CRD roster has a different size")
    for saved, current in zip(source_roster["roster"], provenance["roster"]):
        if ({k: v for k, v in saved.items() if k not in numerical} !=
                {k: v for k, v in current.items() if k not in numerical}):
            raise ValueError(f"Frozen CRD identity, admission or rank differs for {saved['material']}")
        check_number(saved["historical_invisible"], current["historical_invisible"],
                     (saved["material"], "historical_invisible"))
        # Finite-difference frequency error is sensitive to eigensolver roundoff.
        key = "analytic_fd_max_error"
        check_number(saved[key], current[key], (saved["material"], key), rel_tol=1e-7, abs_tol=1e-9)
    decisions = csv_index(directory / "case_results.csv",
                          lambda r: (r["material"], float(r["fraction"]), r["policy"]))
    windows = csv_index(directory / "window_candidates.csv",
                        lambda r: (r["material"], float(r["fraction"]), START_INDEX[float(r["start_cm"])]))
    summary = csv_index(directory / "summary.csv", lambda r: (float(r["fraction"]), r["policy"]))
    if set(summary) != {(fraction, name) for fraction in FRACTIONS for name in ORIGINAL_POLICIES}:
        raise ValueError("Frozen theory summary has an incomplete strategy grid")
    return decisions, windows, summary


def replay(fit, held, provenance, directory):
    original, archived_windows, summary = load_frozen(directory, provenance)
    native = np.ones(len(IR_AXIS), dtype=bool)
    case_rows, rank_rows = [], []
    scope = "held_family" if held else "structure_diagnostic"
    for case in held or fit:
        for fraction_index, fraction in enumerate(FRACTIONS):
            key = case.identity, fraction
            stamp = [SEED, int(case.source_record), fraction_index, 774]
            visible = hidden_view(native, fraction, stamp)
            candidates = legal_windows(native, visible)
            start_rank, end_ranks, winner = rank_windows(case.ir_jacobian, case.nuisance, visible, candidates)
            before, restored = _theory_risks(case, visible, candidates)
            for start in candidates:
                saved = archived_windows.pop((*key, start))
                if saved["family"] != case.family:
                    raise ValueError(f"Frozen candidate element system changed at {key}")
                check_number(saved["end_exclusive_cm"], IR_AXIS[start] + 16, (*key, start, "end"))
                check_number(saved["expected_gain"], before - restored[start], (*key, start, "gain"))
                rank_rows.append(dict(material=case.identity, family=case.family, fraction=fraction,
                                      start_cm=float(IR_AXIS[start]), end_exclusive_cm=float(IR_AXIS[start] + 16),
                                      hard_rank_before=start_rank, hard_rank_after=end_ranks[start],
                                      hard_rank_increase=end_ranks[start] - start_rank, rank_selected=(start == winner),
                                      archived_risk_decrease=float(saved["expected_gain"])))
            fixed_cm = summary[fraction, "fixed"]["fixed_target_cm"]
            choices = {"fixed": _fixed_candidate(candidates, START_INDEX[float(fixed_cm)]) if fixed_cm else None,
                       "random": _pick_random(candidates, stamp + [49]),
                       "schur_gain": min(restored, key=restored.get) if restored else None, "ir_rank": winner}
            if fraction == 0.0 and (len(candidates) or any(start is not None for start in choices.values())):
                raise ValueError("The 0% reference must have no revealed window")
            for name, start in choices.items():
                cm = float(IR_AXIS[start]) if start is not None else None
                cost = POINTS if start is not None else 0
                after = restored[start] if start is not None else before
                if name in ORIGINAL_POLICIES:
                    saved = original.pop((*key, name))
                    saved_cm = float(saved["start_cm"]) if saved["start_cm"] else None
                    saved_counts = tuple(int(saved[k]) for k in ("visible_points", "n_legal_windows", "observed_after_points", "cost_points"))
                    if (saved_cm != cm or saved["family"] != case.family or saved["split"] != scope or
                            saved_counts != (int(visible.sum()), len(candidates), int(visible.sum()) + cost, cost)):
                        raise ValueError(f"Frozen strategy/gap records changed at {(*key, name)}")
                    for field, expected in (("risk_before", before), ("risk_after", after), ("risk_decrease", before - after)):
                        check_number(saved[field], expected, (*key, name, field))
                    before_saved, after_saved, gain = (float(saved[k]) for k in ("risk_before", "risk_after", "risk_decrease"))
                else:
                    before_saved, after_saved, gain = before, after, before - after
                end_rank = end_ranks[start] if start is not None else start_rank
                case_rows.append(dict(material=case.identity, family=case.family, split=scope, fraction=fraction,
                                      policy=name, visible_points=int(visible.sum()), n_legal_windows=len(candidates),
                                      start_cm=cm, cost_points=cost, hard_rank_before=start_rank, hard_rank_after=end_rank,
                                      hard_rank_increase=end_rank - start_rank, risk_before=before_saved,
                                      risk_after=after_saved, risk_decrease=gain))
    if original or archived_windows:
        raise ValueError("The frozen run contains extra decisions or windows outside the reconstructed roster")
    return case_rows, rank_rows, summary


def aggregate(cases, frozen_summary):
    summary, paired = [], []
    by_query = {(r["material"], r["fraction"], r["policy"]): r for r in cases}
    for fraction in FRACTIONS:
        for name in POLICIES:
            rows = [r for r in cases if r["fraction"] == fraction and r["policy"] == name]
            families = defaultdict(list)
            for row in rows:
                families[row["family"]].append(row)
            mean = lambda key: float(np.mean([np.mean([r[key] for r in group]) for group in families.values()]))
            estimate = dict(fraction=fraction, policy=name, n_cases=len(rows), n_element_systems=len(families),
                            eligible_cases=sum(r["cost_points"] == POINTS for r in rows),
                            macro_hard_rank_increase=mean("hard_rank_increase"), macro_risk_decrease=mean("risk_decrease"))
            if name in ORIGINAL_POLICIES:
                prior = frozen_summary[fraction, name]
                for field in ("n_cases", "eligible_cases", "macro_risk_decrease"):
                    check_number(prior[field], estimate[field], (fraction, name, field))
                check_number(prior["n_families"], estimate["n_element_systems"], (fraction, name, "n_families"))
            summary.append(estimate)
            if name != "ir_rank":
                delta_rank, delta_risk = [], []
                for group in families.values():
                    other = [by_query[r["material"], fraction, "ir_rank"] for r in group]
                    if any(a["cost_points"] != b["cost_points"] for a, b in zip(group, other)):
                        raise ValueError("Paired strategies did not have the same acquisition cost")
                    delta_rank.append(np.mean([b["hard_rank_increase"] - a["hard_rank_increase"] for a, b in zip(group, other)]))
                    delta_risk.append(np.mean([b["risk_decrease"] - a["risk_decrease"] for a, b in zip(group, other)]))
                paired.append(dict(fraction=fraction, comparator=name, n_cases=len(rows), n_element_systems=len(families),
                                   eligible_pairs=estimate["eligible_cases"], window_budget_points=POINTS if fraction else 0,
                                   ir_rank_minus_comparator_rank_increase=float(np.mean(delta_rank)),
                                   ir_rank_minus_comparator_risk_decrease=float(np.mean(delta_risk))))
    return summary, paired


def admission_scope(provenance):
    def nonhydrogen(formula):
        return set(re.findall(r"[A-Z][a-z]?", formula)) - {"H"}

    ledger = provenance["roster"]
    fit = [r for r in ledger if r["theory_partition"] == "fit_family"]
    held = [r for r in ledger if r["theory_partition"] == "held_family"]
    near_chemistry = [dict(fitted=a["material"], fitted_formula=a["formula"], held=b["material"], held_formula=b["formula"],
                           shared_nonhydrogen_elements=sorted(nonhydrogen(a["formula"])))
                      for a in fit for b in held if nonhydrogen(a["formula"]) == nonhydrogen(b["formula"])]
    return dict(historical_records=provenance["parsed_records"], historically_accepted=provenance["historically_accepted"],
                historically_rank_deficient=provenance["historically_rank_deficient"], admitted_records=provenance["accepted_cases"],
                admitted_element_systems=provenance["accepted_families"], fitted_records=len(fit), held_records=len(held),
                held_exact_element_systems=provenance["held_families"], records_by_element_system=dict(Counter(
                    r["family"] for r in ledger if r["status"] == "accepted")),
                broader_chemistry_flags=near_chemistry,
                caveats=["Recorded families are exact element systems. Broader families can cross the original partition.",
                         "The frozen roster used rounded IR and Raman spectral signatures for duplicate detection. CRD cell, atomic positions and space groups were not used for near-isostructural screening.",
                         "The empirical contact ledger supports exact formula-system and archive identifier checks. It lacks a verified structure crosswalk and does not establish alias or near-structure clearance.",
                         "Same nonhydrogen elements is a chemical similarity flag. For example, the magnesium phosphate records mp-5427 and mp-23740 have different reduced formulas and space groups."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--theory-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source, out = args.theory_dir.resolve(), args.out.resolve()
    if source == out or source in out.parents:
        parser.error("Choose a separate output directory outside the original theory-window run")
    fit, held, provenance = build_crd_cases(args.bundle, SEED)
    cases, windows, frozen_summary = replay(fit, held, provenance, source)
    summary, paired = aggregate(cases, frozen_summary)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "case_results.csv", cases)
    write_csv(out / "candidate_ranks.csv", windows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired_against_ir_rank.csv", paired)
    write_json(out / "audit.json", dict(seed=SEED, source_theory_dir=str(source), candidate_count=len(windows),
               validated_original_policy_rows=sum(r["policy"] in ORIGINAL_POLICIES for r in cases),
               cutoff=EIGENVALUE_CUTOFF, standardized_logmass_scale=DELTA, per_measurement_noise=NOISE,
               rank_input="IR information only, with joint Schur marginalization over original instrument nuisances",
               tie_break="lowest start wavenumber among windows with the greatest hard-rank increase",
               risk="same frozen Raman-grid derivative task risk, used for scoring after IR-only selection",
               scope="supplemental simulated one-window audit; no measured targets, gate or original experiment changes",
               admission=admission_scope(provenance)))


if __name__ == "__main__":
    main()
