"""Decide P0 from actual budget-compatible spectra and matching simple controls."""

import argparse
from pathlib import Path

import numpy as np

from sbx_launch import read_table, write_table
from specbridgex.run import write_json


ARMS = ("F1", "F2", "F3", "F4")
POINTS = ("fp100", "fp130")
METRICS = ("rmse", "peak_f1", "recall", "fp_per_spectrum")


def number(row, key):
    aliases = {"top1": ("top1", "retrieval_top1"), "recall": ("recall", "peak_recall")}
    return next(float(row[k]) for k in aliases.get(key, (key,)) if row.get(k) not in (None, ""))


def eligible(value):
    return str(value).lower() in ("true", "1")


def choose(rows):
    def quality(r):
        return -r["rmse"], r["peak_f1"], r["recall"], r["top1"]
    def outranks(a, b):
        x,y=quality(a),quality(b)
        return x!=y and all(a>=b for a,b in zip(x,y))
    front = [r for r in rows if not any(outranks(other, r) for other in rows)]
    if not front:
        return None, []
    best = min(front, key=lambda r: (-r["matched_min_recall_gain"], r["rmse"], -r["top1"], r["arm"]))
    return best["arm"], [r["arm"] for r in front]


def correct_species(path, model):
    rows = [r for r in read_table(path) if r["model"] == model and r["condition"] == "correct"]
    result = {r["species"]: r for r in rows}
    if len(rows) != 88 or len(result) != len(rows):
        raise ValueError(f"Unexpected species roster for {model} in {path}")
    return result


def paired_delta(candidate, reference):
    species = sorted(candidate)
    if set(species) != reference.keys() or any(candidate[s]["fold"] != reference[s]["fold"] for s in species):
        raise ValueError("Cannot pair results from different species or fold rosters")
    samples = np.random.default_rng(2026).integers(0, len(species), size=(10000, len(species)))
    result = {"n_species": len(species)}
    for metric in METRICS:
        delta = np.asarray([number(candidate[s], metric)-number(reference[s], metric) for s in species])
        interval = np.quantile(delta[samples].mean(axis=1), [.025, .975])
        result.update({f"delta_{metric}": float(delta.mean()), f"delta_{metric}_lo95": float(interval[0]),
                       f"delta_{metric}_hi95": float(interval[1])})
    return result


def paired_report(out):
    rows = []
    legacy = out / "anchors/legacy"
    baseline = {m: correct_species(legacy / "original/species.csv", m) for m in ("B", "B_G")}
    for arm in ARMS:
        matched = out / f"anchors/matched/{arm}"
        for point in ("raw050", *POINTS):
            candidate = correct_species(out / f"A/seed-2026/{arm}/report/{point}/species.csv", arm)
            groups = {"frozen_original": baseline}
            for name, directory in (("legacy", legacy), ("matched", matched)):
                groups[name] = {m: correct_species(directory / point / "species.csv", m)
                                for m in ("M3", "equal", "pure_donor")}
            for label, group in groups.items():
                for model, reference in group.items():
                    rows.append(dict(arm=arm, operating_point=point, reference_group=label,
                                     reference_model=model, **paired_delta(candidate, reference)))
    write_table(out / "p0_paired_comparisons.csv", list(rows[0]), rows)


def run(out):
    legacy = read_table(out / "anchors/legacy/summary.csv")
    raw = {r["model"]: r for r in legacy if r["operating_point"] == "original"}
    results = []
    for arm in ARMS:
        matched = read_table(out / f"anchors/matched/{arm}/summary.csv")
        report = out / f"A/seed-2026/{arm}/report"
        live = read_table(report / "live_row.csv")[0]
        for point in POINTS:
            row, = [r for r in read_table(report / point / "summary.csv") if r["condition"] == "correct"]
            meters = {k:number(row,k) for k in ("rmse", "peak_f1", "recall", "fp_per_spectrum", "top1")}
            checks = dict(budget_pass=eligible(live[point+"_budget_eligible"]),
                          rmse_pass=meters["rmse"]<=min(.1204,number(raw["M3"],"rmse"))
                          and all(meters["rmse"]<number(raw[k],"rmse") for k in ("B","B_G")),
                          frozen_peak_recovery_pass=all(meters[k]>number(raw[m],k)
                              for m in ("B","B_G") for k in ("peak_f1", "recall")),
                          top1_entry=meters["top1"]>.35)
            comparisons, gains = {}, []
            for name, group in (("legacy", legacy), ("matched", matched)):
                atpoint = {r["model"]: r for r in group if r["operating_point"] == point}
                for model in ("M3", "equal", "pure_donor"):
                    other = atpoint[model]
                    same_fp = eligible(other["budget_eligible"]) and meters["fp_per_spectrum"] <= number(other,"fp_per_spectrum")+1e-12
                    recall_gain = meters["recall"]-number(other,"recall")
                    win = same_fp and recall_gain>0 and meters["peak_f1"]>number(other,"peak_f1")
                    comparisons[f"{name}_{model}_same_fp_win"] = win
                    comparisons[f"{name}_{model}_rmse_delta"] = meters["rmse"] - number(other, "rmse")
                    comparisons[f"{name}_{model}_f1_delta"] = meters["peak_f1"] - number(other, "peak_f1")
                    comparisons[f"{name}_{model}_fp_delta"] = meters["fp_per_spectrum"] - number(other, "fp_per_spectrum")
                    if name=="matched" and model in ("M3","equal"):
                        checks[f"matched_{model}_pass"] = win
                        gains.append(recall_gain)
                if name=="matched":
                    matched_top1 = number(atpoint["pure_donor"],"top1")
            results.append(dict(arm=arm,operating_point=point,**meters,**checks,**comparisons,
                rmse_gap_to_target=meters["rmse"]-.1204, top1_gap_to_entry=.35-meters["top1"],
                top1_stretch=meters["top1"]>=.38, top1_above_old_pure=meters["top1"]>number(raw["pure_donor"],"top1"),
                top1_above_matched_pure=meters["top1"]>matched_top1, matched_min_recall_gain=min(gains),
                qualifies=all(checks.values())))
    write_table(out/"p0_verdict.csv",list(results[0]),results)
    paired_report(out)
    by_point={}
    for point in POINTS:
        pool=[r for r in results if r["operating_point"]==point]
        candidates=[r for r in pool if r["qualifies"]]
        by_point[point]=dict(winner=choose(candidates)[0],qualified=[r["arm"] for r in candidates],
                             pareto=choose([r for r in pool if r["budget_pass"]])[1],
                             unrestricted_diagnostic_pareto=choose(pool)[1])
    common=set(by_point["fp100"]["qualified"]) & set(by_point["fp130"]["qualified"])
    both=choose([r for r in results if r["operating_point"]=="fp100" and r["arm"] in common])[0]
    write_json(out/"p0_winners.json",dict(seed=2026,by_point=by_point,co_primary_common_qualifiers=sorted(common),
        recommended=both or by_point["fp100"]["winner"] or by_point["fp130"]["winner"]))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
