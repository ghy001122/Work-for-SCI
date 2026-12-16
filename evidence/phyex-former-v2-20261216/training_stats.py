"""Reconstruct fit-side evidence from curves and crossed selection rows.

No call to the prediction model or to any outer-fold target. Run after inner
selection and selected refits. The unit of an inner row is one view. Initial
fit and refit rows, by contrast, can have multiple deduplicated anchors.
"""
import argparse
from ast import literal_eval
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
FIT = json.loads((ROOT / "PhyExV2/run_spec.json").read_text(encoding="utf8"))["fit"]
PLAN = {(s, lr, e) for s in FIT["seeds"] for lr in FIT["learning_rates"]
        for e in FIT["checkpoint_epochs"]}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(table, data):
    out = TABLES / (table + ".csv")
    temp = out.with_suffix(".tmp")
    pd.DataFrame(data).to_csv(temp, index=False, encoding="utf8")
    os.replace(temp, out)


def fit_record(folder, f, directory, expected):
    data = load(folder / directory / "curve.json")
    config = data["config"]
    if (config["seed"], config["lr"], config["epochs"]) != expected:
        raise ValueError("configuration mismatch: " + directory)
    if [line["epoch"] for line in data["curve"]] != list(range(1, expected[2] + 1)):
        raise ValueError("incomplete training curve")
    base = dict(fold=f, path=directory, **config)
    rows = [dict(**base, **line) for line in data["curve"]]
    if not all(np.isfinite(line["mean_batch_loss"]) and line["max_grad_norm"] > 0
               for line in rows):
        raise ValueError("nonfinite training curve")
    return rows, data["data"]


def training_rows(folder, f, lock):
    curves, roles = [], {}
    for seed in FIT["seeds"]:
        for lr in FIT["learning_rates"]:
            rows, state = fit_record(folder, f, "s%d_lr%g" % (seed, lr), (seed, lr, FIT["epochs"]))
            curves.extend(rows)
            if state != roles.setdefault(state["role"], state):
                raise ValueError("training opportunity set changed")
    if lock["mode"] == "refit":
        rows, state = fit_record(folder, f, "refit", (lock["seed"], lock["lr"], lock["epochs"]))
        curves.extend(rows)
        roles[state["role"]] = state
    for key, state in roles.items():
        with np.load(ROOT / "cache" / (key + ".npz")) as z:
            eligible = z["label_eligible"]
            legal = z["input_ok"] & z["input_valid"] & z["input_member_ok"].any(-1)
            legal &= (eligible & z["input_mask"].any(-1))[:, None]
            gain, lost, dfp = z["label_gain"], z["label_lost"], z["label_dfp"]
            good = legal & (gain > 0) & (lost == 0) & (dfp <= 0)
            harm = legal & ((lost > 0) | (dfp > 0))
            outside = good & (z["label_outside"] > 0)
            if (int(legal.sum()), int(good.sum()), int(outside.sum())) != (
                    state["legal"], state["good"], state["good_outside"]):
                raise ValueError("label and fit counters disagree")
            state.update(fold=f, first_locked=int((~eligible).sum()), no_action=int(
                (eligible & ~legal.any(1)).sum()), harmful=int(harm.sum()),
                neutral=int((legal & ~harm & ~good).sum()), good_anchor_rows=int(good.any(1).sum()),
                outside_good_anchor_rows=int(outside.any(1).sum()),
                keep_only_anchor_rows=int((legal.any(1) & ~good.any(1)).sum()))
    return curves, list(roles.values())


def flag(series):
    labels = series.astype(str).str.lower().map({"false": False, "true": True, "0": False,
                                                "1": True, "0.0": False, "1.0": True})
    if labels.isna().any():
        raise ValueError("bad flag: " + str(series.name))
    return labels.to_numpy(bool)


def checkpoint_rows(folder, f, lock):
    inner = pd.read_csv(TABLES / ("inner%d.csv" % f), float_precision="round_trip")
    points = {literal_eval(k): v for k, v in load(TABLES / ("points%d.json" % f)).items()}
    # The first six tie-breakers precede the deterministic seed/LR ordering.
    def order(key):
        q = points[key]["pooled"]
        return (q["deg_f1"], q["outside3"], q["net_tp"], -q["deg_fp"], -q["edits"], -key[2])
    ranks = [order(k) for k, v in points.items() if v["feasible"]]
    with np.load(ROOT / "cache" / ("val%d.npz" % f)) as z:
        valid = z["input_ok"] & z["input_valid"] & z["input_member_ok"].any(-1)
        valid &= z["input_mask"].any(-1)[:, None]
        valid &= (z["first"] == z["input_anchor"]).all(-1)[:, None]
        prior = z["input_prior"]
    groups = inner.groupby(["seed", "lr", "epoch"], sort=True)
    if set(groups.groups) != PLAN:
        raise ValueError("incomplete checkpoint selection results")
    for (seed, lr, epoch), rows in groups:
        if len(rows) != len(valid) or rows.species.nunique() != 22 or not rows.role.eq("inner").all():
            raise ValueError("wrong inner denominator or role")
        stem = "s%d_lr%g/e%d" % (seed, lr, epoch)
        with np.load(folder / (stem + ".npz")) as z:
            gate = z["prior_weight"][valid]
            shift = gate * prior[valid]
        active, passed = map(flag, (rows.valid, rows.accepted))
        if active.sum() != valid.any(1).sum() or np.any(passed & ~active):
            raise ValueError("validity and decision mismatch")
        locked = flag(rows.first_edit)
        net = rows.top_tp.to_numpy() - rows.base_tp.to_numpy()
        dfp = rows.top_fp.to_numpy() - rows.base_fp.to_numpy()
        net_gain = active & (net > 0) & (dfp <= 0)
        outside = rows.top_new3.to_numpy() > 0
        cascade = rows["mode"].eq("cascade").to_numpy()
        finite = np.isfinite(rows.tau.to_numpy(float))
        key = (seed, lr, epoch)
        decision = points[key]
        pooled = decision["pooled"]
        tied = bool(ranks and decision["feasible"] and order(key) == max(ranks))
        result = dict(fold=f, seed=seed, lr=lr, epoch=epoch, checkpoint=stem + ".pt",
                      fold_mode=lock["mode"], refitted=(lock["mode"] == "refit" and
                          (seed, lr, epoch) == (lock["seed"], lock["lr"], lock["epochs"])),
                      pooled_feasible=decision["feasible"], top_rank_before_seed_lr=tied,
                      n_before_seed_lr=ranks.count(max(ranks)) if ranks else 0,
                      pooled_clean_f1=pooled["clean_f1"], pooled_deg_f1=pooled["deg_f1"],
                      pooled_deg_fp=pooled["deg_fp"], pooled_outside=pooled["outside3"],
                      pooled_net_tp=pooled["net_tp"], pooled_edits=pooled["edits"],
                      views=len(rows), first_locked=int(locked.sum()),
                      no_action=int((~active & ~locked).sum()), legal_top=int(active.sum()),
                      top_negative=int((active & rows.score.lt(0).to_numpy()).sum()),
                      top_net_tp_up_fp_not_up=int(net_gain.sum()),
                      top_fp_up=int((active & (dfp > 0)).sum()),
                      top_blocked_by_base=int((active & ~cascade).sum()),
                      top_blocked_by_inf=int((active & cascade & ~finite).sum()),
                      top_below_threshold=int((active & cascade & finite & ~passed).sum()),
                      accepted=int(passed.sum()),
                      accepted_net_tp_up_fp_not_up=int((passed & net_gain).sum()),
                      accepted_net_tp=int(net[passed].sum()), accepted_net_fp=int(dfp[passed].sum()),
                      accepted_outside=int(rows.top_new3.to_numpy()[passed].sum()),
                      eligible_trials=gate.size, gate_mean=float(gate.mean()) if gate.size else None,
                      gate_negative_fraction=float((gate < 0).mean()) if gate.size else None,
                      prior_abs_shift_mean=float(np.abs(shift).mean()) if gate.size else None)
        if "top_lost" in rows:
            good = net_gain & rows.top_lost.eq(0).to_numpy()
            result.update(top_good=int(good.sum()), top_good_outside=int((good & outside).sum()),
                          accepted_good=int((passed & good).sum()),
                          accepted_good_outside=int((passed & good & outside).sum()))
        yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", type=int, choices=range(4), help="one fold; outputs get a matching suffix")
    args = p.parse_args()
    folds = range(4) if args.fold is None else [args.fold]
    updates, curves, roles, checkpoints = [], [], [], []
    for f in folds:
        folder = ROOT / "weights" / ("f%d" % f)
        first = load(folder / "first.json")
        if not first["reload"] or first["delta_l2"] <= 0:
            raise ValueError("no verified update in fold %d" % f)
        updates.append(dict(fold=f, **{k: v for k, v in first.items() if k != "data"}))
        lock = load(ROOT / ("lock%d.json" % f))
        c, r = training_rows(folder, f, lock)
        curves.extend(c)
        roles.extend(r)
        checkpoints.extend(checkpoint_rows(folder, f, lock))
    suffix = "" if args.fold is None else "_f%d" % args.fold
    for name, data in [("first_updates", updates), ("training_curves", curves),
                       ("training_opportunities", roles), ("inner_funnel", checkpoints)]:
        write(name + suffix, data)
    print("Verified checkpoints:", len(checkpoints), "epoch records:", len(curves),
          "fit/refit role-local summaries:", len(roles), flush=True)


if __name__ == "__main__":
    main()
