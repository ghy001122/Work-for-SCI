"""Verify archived validation choices and threshold grids, without refitting or searching for new actions."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import policy
import render
from roles import base

R = Path(__file__).resolve().parents[1]
T, C, K = R/"tables", R/"cache", R/"configs"


def config(name):
    return json.loads((K/name).read_text(encoding="utf-8-sig"))


def replay_precheck(f):
    refs = pd.read_csv(T/f"precheck_views{f}.csv", float_precision="round_trip")
    decisions = pd.read_csv(T/"precheck.csv", float_precision="round_trip")
    selected = defaultdict(list)
    with (T/f"precheck_actions{f}.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["step"] in ("C4strict","C4near"):
                selected[row["step"], int(row["row"])].append(row)
    z = base.read(C/f"precheck{f}_anchor.npz")
    assert len(set(zip(z["i"],z["c"])))==len(z["i"])
    assert set(z["i"])==set(base.scopes()[f"{f}/inner0"]["query"])
    truth = base.corpus()
    result = {}
    for step in ("C0","C4strict","C4near"):
        frame = refs[refs.step==step].sort_values("row")
        assert np.array_equal(frame["row"],np.arange(len(z["i"])))
        assert np.array_equal(frame.i,z["i"]) and np.array_equal(frame.c,z["c"])
        assert np.array_equal(truth["ids"][z["i"]],frame.sample_id)
        assert np.array_equal(truth["species"][z["i"]],frame.species)
        for item in frame.itertuples(index=False):
            y = z["C0"][item.row].astype(float)
            lines = selected[step,item.row]
            assert len(lines)==item.n_actions<=3
            assert len({l["family"] for l in lines})==len(lines)
            original = render.peaks(y)
            for j,line in enumerate(lines):
                assert int(line["position"])==j
                assert int(line["i"])==item.i and line["sample_id"]==item.sample_id
                y += render.components(float(line["mu"]), float(line["width"]), float(line["area"]))
                assert render.protected(original,y)
            stats,_,_ = render.score(base.truth(item.i), y)
            np.testing.assert_allclose(stats,[item.tp,item.fp,item.fn,item.rmse],atol=1e-12,rtol=0)
        group = frame[frame.c>0].groupby(["species","condition"])
        a = group[["tp","fp","fn"]].sum()
        assert len(a)==22*4
        f1 = ((2*a.tp)/(2*a.tp+a.fp+a.fn)).fillna(1).mean()
        fp = (a.fp/group.size()).mean()
        row = decisions[(decisions.fold==f)&(decisions.step==step)].iloc[0]
        np.testing.assert_allclose([f1,fp,a.tp.sum(),a.fp.sum()],[row.macro_f1,row.macro_fp,row.tp,row.fp],
                                   rtol=0,atol=1e-12)
        result[step] = {"tp":int(row.tp),"fp":int(row.fp),"macro_f1":float(f1)}
        if step!="C0":
            ok = (row.delta_f1>=.015 and row.net_tp>=10 and row.benefit_species>=5 and
                  row.retention>=.95 and row.delta_fp<=policy.BUD[step[2:]]+1e-12)
            assert bool(ok)==config(f"gate{f}.json")[step[2:]]["passed"]==True
    return dict(views=len(z["i"]), diagnostic=result)


def grid(path):
    data = pd.read_csv(path, float_precision="round_trip")
    for budget,limit in policy.BUD.items():
        legal = (data.d_clean>=-.003-1e-12)&(data.d_macro_fp<=limit+1e-12)
        assert np.array_equal(legal,data[budget])
    for _,part in data.groupby(["method","epoch"]):
        anchor = part[np.isinf(part.tau)]
        assert len(anchor)==1 and int(anchor.iloc[0].edits)==0
        for k in ("tp","fp","f1","macro_fp","clean"):
            np.testing.assert_allclose(part[k]-anchor.iloc[0][k],part["d_"+k],atol=1e-12,rtol=0)
    return data


def match(choice, expected):
    for k,v in choice.items():
        if isinstance(v,float):
            assert math.isclose(v,expected[k],abs_tol=1e-13,rel_tol=0), (k,v,expected[k])
        else:
            assert v==expected[k], (k,v,expected[k])


def check_ties(frame):
    # YAML puts edits before epoch. Verify that swapping them in the executed
    # sort selects the same row in every archived near-budget group.
    feasible = frame.loc[frame.near]
    def winner(ties):
        return feasible.sort_values(["f1","tp","macro_fp",*ties,"tau"],
              ascending=[False,False,True,True,True,False]).index[0]
    assert winner(["epoch","edits"])==winner(["edits","epoch"])


def run():
    folds = []
    epochs = calibration = tie_groups = stage_pairs = 0
    for f in range(4):
        pre = replay_precheck(f)
        lock = config(f"lock{f}.json")
        inner = config(f"inner{f}.json")
        first = grid(T/f"epochs{f}.csv")
        epochs += len(first)
        chosen = inner["PSG"]
        optional = chosen["enabled"] and chosen["d_tp"]>0 and chosen["outside"]>0 and (
            chosen["lost"]<=.05*chosen["old"] and chosen["better_beyond"])
        assert optional==lock["conditional_B"]
        if optional:
            second = grid(T/f"epochs{f}B.csv")
            epochs += len(second)
        for method in ("Det","PSG","MLP"):
            trial = first[first.method==method]
            check_ties(trial)
            tie_groups += 1
            choice = policy.choice(trial, "near", True)
            match(choice, inner[method])
            match(policy.choice(trial[trial.epoch==choice["epoch"]],"strict"),inner[method]["strict_same_epoch"])
            if optional and method!="Det":
                other = second[second.method==method]
                check_ties(other)
                tie_groups += 1
                alt = policy.choice(other, "near", True)
                def rank(v):
                    return (v["d_f1"], v["d_tp"], -v["d_macro_fp"], -v["epoch"], -v["edits"])
                assert rank(alt)<=rank(choice)
                def yaml_order(v):
                    return (*rank(v)[:3], -v["edits"], -v["epoch"])
                assert yaml_order(alt)<=yaml_order(choice)
                stage_pairs += 1
            match(choice, lock[method])
            assert lock[method]["stage"]=="A"
        for p in range(2):
            for h in range(2):
                cal = config(f"cal{f}_{p}_{h}.json")
                file = T/f"calibration{f}_{p}_{h}.csv"
                if file.is_file():
                    data = grid(file)
                    assert set(data.method)=={m for m in ("PSG","Det","MLP") if lock[m]["enabled"]}
                    calibration += len(data)
                for m in ("PSG","Det","MLP"):
                    for b in ("near","strict"):
                        if lock[m]["enabled"]:
                            assert file.is_file()
                            sub = data[data.method==m]
                            assert (sub.epoch==lock[m]["epoch"]).all() and (sub.dest==h).all()
                            match(policy.choice(sub,b),cal[m][b])
                        else:
                            assert cal[m][b]==dict(tau="inf",reason="locked fallback")
        folds.append(dict(fold=f, psg_enabled=lock["PSG"]["enabled"], mlp_enabled=lock["MLP"]["enabled"],
                          optional_suppression_tested=optional, **pre))
    return dict(verified=True, scope="Label-assisted validation combinations and choices only, no new search",
                tie_orders_same_winners=tie_groups, tie_orders_same_stage_decisions=stage_pairs,
                selection_rows=epochs,calibration_rows=calibration,folds=folds)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for verification.")
    print(json.dumps(run(),indent=2))
