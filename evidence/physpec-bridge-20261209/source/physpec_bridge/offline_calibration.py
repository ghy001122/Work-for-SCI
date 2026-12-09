"""Fail-closed reconstruction of budget selection and release-direction provenance."""
from itertools import product

import numpy as np
import pandas as pd

from .report import BUDGETS
from .report_arm import FROC_OFFSETS


def read(path):
    return pd.read_csv(path, low_memory=False, float_precision="round_trip")


def check(actual, expected, label, atol=1e-10):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float),
                               equal_nan=True, atol=atol, rtol=0, err_msg=label)


def numeric_tau(series):
    numbers = series.map(lambda value: np.inf if value=="ALL_OFF" else float(value))
    if numbers.isna().any():
        raise ValueError("Missing threshold")
    return numbers


def ids(field):
    values = str(field).split("|")
    if len(set(values)) != len(values):
        raise ValueError("Duplicated calibration identities")
    return set(values)


def one_row(frame, label):
    if len(frame) != 1:
        raise ValueError(f"{label} requires exactly one row, found {len(frame)}")
    return frame.iloc[0]


def ranked(part, point, action):
    bound = BUDGETS[point]
    check(part.Q, (part.macro_f1-.18)/.02 + (.122-part.rmse)/.002, "calibration Q", atol=1e-12)
    if not np.isfinite(part[["Q", "recall", "actual_fp"]].to_numpy()).all():
        raise ValueError("Non-finite calibration score")
    legal = part[part.actual_fp <= bound]
    keys = ["Q", "recall", "actual_fp"]
    ascending = [False, False, True]
    if action:
        keys += ["mean_actions", "numeric_tau", "c_base", "w_mse", "slot"]
        ascending += [True, False, False, True, True]
    else:
        keys += ["slot"]
        ascending += [False]
    if legal.empty:
        legal = part[part.actual_fp == part.actual_fp.min()]
    return legal.sort_values(keys, ascending=ascending, kind="stable").iloc[0]


def directions(directory, roster, kind, records):
    """Validate opposite-half admissibility, unrounded grid decision and the actual released settings."""
    results = []
    for fold in range(4):
        folder = directory / f"fold{fold}"
        if kind == "classic":
            params = read(folder / "selected_static.csv")
            grid = read(folder / "static_grid.csv")
            if len(grid) != 44 or grid.duplicated(["score_half", "slot"]).any():
                raise ValueError(f"Incomplete static grid in {folder}")
        else:
            params = read(folder / "thresholds.csv")
            if kind == "action":
                grid = read(folder / "calibration_grid.csv")
                grid["numeric_tau"] = numeric_tau(grid.tau)
                if "tau_numeric" in grid:
                    check(grid.numeric_tau, grid.tau_numeric, "threshold encoding")
                if len(grid) != 384 or grid.duplicated(["score_half","point","c_base","w_mse","slot"]).any():
                    raise ValueError(f"Incomplete 384-row Q grid in {folder}")
                if set(grid.arm) != {directory.name} or set(grid.fold) != {fold} or set(grid.seed) != {int(directory.parent.name.split("-")[1])}:
                    raise ValueError(f"Calibration provenance mismatch in {folder}")
        if len(params) != 4 or set(zip(params.score_half, params.point)) != set(product([0,1], BUDGETS)):
            raise ValueError(f"Expected four frozen half-budget records in {folder}")
        for half, point in product([0,1], BUDGETS):
            pick = one_row(params[(params.score_half==half) & (params.point==point)], "frozen half")
            use = (roster.folds==fold) & (roster.halves==half)
            adapt = (roster.folds==fold) & (roster.halves!=half)
            fit, held = set(roster.species[adapt]), set(roster.species[use])
            if len(fit)!=11 or len(held)!=11 or fit & held:
                raise ValueError("Illegal 11/11 roster")
            if kind == "classic":
                if ids(pick.adaptation_species) != fit:
                    raise ValueError("Classic adaptation species differ")
                if "calibration_groups" in pick:
                    groups=[ids(s) for s in pick.calibration_groups.split(";")]
                    if len(groups)!=3 or [len(s) for s in groups]!=[4,4,3] or set.union(*groups)!=fit:
                        raise ValueError("Classic inner groups omit, duplicate or expose held species")
            else:
                if ids(pick.adapt_ids) != set(roster.ids[adapt]) or (kind=="action" and ids(pick.fit_species)!=fit):
                    raise ValueError("Adaptation identities differ from opposite-half roster")
            published = records[point]
            fp = pick.adaptation_fp if kind=="classic" else pick.adapt_fp
            feasible = bool(pick.feasible) if kind=="classic" else not bool(pick.infeasible)
            if feasible != (fp<=BUDGETS[point]):
                raise ValueError("Unrounded adaptation feasibility differs")
            values = {}
            if kind == "classic":
                part = grid[grid.score_half==half]
                if set(part.slot)!=set(range(22)):
                    raise ValueError("Static grid slots differ")
                best = ranked(part,point,False)
                check(best.slot, pick.threshold_slot, "static threshold slot")
                tau = float(np.r_[np.arange(21)/20., np.inf][int(best.slot)])
                check(tau, pick.tau, "static metadata tau")
                check(best.actual_fp,fp,"static adaptation FP")
                values.update(tau=tau, adaptation_feasible=feasible, adaptation_fp=fp)
            else:
                values.update(c_base=pick.c_base, g=pick.g, infeasible=not feasible)
                if kind == "action":
                    adapt_id_list = pick.adapt_ids.split("|")
                    adapt_species = np.array([roster.species[roster.lookup[s]] for s in adapt_id_list])
                    withheld_g = np.array([float(v) for v in pick.oof_g.split("|")])
                    if withheld_g.shape != adapt_species.shape or not np.isfinite(withheld_g).all():
                        raise ValueError("Missing held-out gain estimates")
                    for group in (sorted(fit)[i::3] for i in range(3)):
                        gains = withheld_g[np.isin(adapt_species,group)]
                        if not len(gains) or not np.all(gains==gains[0]):
                            raise ValueError("Inconsistent gain within registered held-out species group")
                    part = grid[(grid.score_half==half) & (grid.point==point)]
                    if set(zip(part.c_base,part.w_mse,part.slot))!=set(product([.92,1.],[.25,.75],range(24))):
                        raise ValueError("Unexpected 96-point parameter grid")
                    if not np.array_equal(part.feasible.to_numpy(), part.actual_fp.to_numpy()<=BUDGETS[point]):
                        raise ValueError("Wrong unrounded feasibility flags in grid")
                    best = ranked(part,point,True)
                    selected = one_row(part[part.selected==True], "grid selection")
                    for col in ["slot","c_base","w_mse","Q"]:
                        check(best[col],selected[col],"marked grid winner "+col)
                        check(best[col],pick[col],"frozen grid winner "+col)
                    check(best.actual_fp,fp,"action adaptation FP")
                    check(best.numeric_tau,numeric_tau(pd.Series([pick.tau])).iloc[0],"frozen tau")
                    values.update(w_mse=pick.w_mse, tau=best.numeric_tau, slot=pick.slot,
                                  tau_slot=pick.slot, adaptation_feasible=feasible, adaptation_fp=fp)
                    tau_by_slot=part[(part.c_base==pick.c_base)&(part.w_mse==pick.w_mse)].set_index("slot").numeric_tau
                    path=tau_by_slot.loc[np.clip(int(pick.slot)+FROC_OFFSETS,0,23)].to_numpy()
                    observed=published["event_froc_tau"][use]
                    check(observed,np.tile(path.astype(observed.dtype),(use.sum(),1)),"event FROC threshold path")
                else:
                    for key,value in [("adaptation_feasible",feasible),("adaptation_fp",fp)]:
                        if key in published:values[key]=value
            for key, value in values.items():
                check(published[key][use],value,"frozen release parameter "+key)
            results.append(dict(seed=int(directory.parent.name.split("-")[1]),arm=directory.name,fold=fold,
                                score_half=half,point=point,adapt_species=11,score_species=11,adapt_fp=fp,
                                feasible=feasible,slots=96 if kind=="action" else 22 if kind=="classic" else 1))
    return results
