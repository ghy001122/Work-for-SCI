"""Portable one-command CPU replay. Only NumPy, pandas and Python are needed.

Run: python -B src/replay.py
Inputs: frozen original count tables, inner count/identity records, the fixed
training trajectory log, evaluation seals, formal counts and four-step records.
No project outside this run directory is needed. No training, target parsing,
model inference, GPU, plotting, network, threshold refitting or writes by default.
"""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import numpy as np
import pandas as pd

import legacy
import oracle
import official
import fourstep
import domain

R = Path(__file__).resolve().parents[1]
K, T, S = R/"configs", R/"tables", R/"sealed"
COND = np.asarray(official.COND)
GRID = [0.,.05,.1,.25,np.inf]


def cfg(name):
    return json.loads((K/(name+".json")).read_text(encoding="utf-8-sig"))


def check_close(a,b,note=""):
    np.testing.assert_allclose(a,b,atol=2e-12,rtol=2e-12,equal_nan=True,err_msg=note)


def _priority(r):
    return (not r["ok"],0 if r["ok"] else r["penalty"],-r["J"],r["fp"],r.get("epoch",0),r["rank"])


def _verify_stats(row,d,reference,cap=1.30):
    weights = [.5,.125,.125,.125,.125]
    g = row["g"]
    check_close(row["J"],sum(w*(c["f1"]/.02-c["rmse"]/.002) for c,w in zip(g,weights)))
    check_close(row["fp"],np.dot(weights,[c["fp"] for c in g]))
    checks = [(d["g"][0]["f1"]-.003-g[0]["f1"])/.003,
              (g[0]["rmse"]-d["g"][0]["rmse"]-.001)/.001,
              (g[0]["fp"]-cap)/.1]
    if row["top"] is not None and d["top"] is not None:
        checks.append((d["top"]-.015-row["top"])/.015)
    if reference:
        for field,limit in (("fp",.1),("zero",.05)):
            diff = [now[field]-ref[field] for now,ref in zip(g[1:],reference["g"][1:])]
            checks.append((np.mean(diff)-limit)/limit)
    checks.append(sum(now["zero"]==1 and min(base["zero"],ref["zero"])<1
                      for now,base,ref in zip(g,d["g"],(reference or d)["g"])))
    penalty = sum(max(v,0) for v in checks)
    check_close(row["penalty"],penalty)
    assert row["ok"]==(penalty<=1e-9)


def locks(gates):
    """Recompute the training-side guards and the unique winning epoch/threshold."""
    with (T/"train_trials.csv").open("r",encoding="utf-8-sig",newline="") as f:
        trials = list(csv.DictReader(f))
    selected = {}
    for fold,gate in gates.items():
        config = cfg(f"lock{fold}")
        rules = cfg(f"rule{fold}")
        assert config["seed"]==2026 and config["menu_gate"]==gate
        for option in rules["options"]:
            _verify_stats(option,rules["D"],None)
        ref = min(rules["options"],key=_priority)
        assert ref["q"]==rules["q"] and ref["p"]==rules["p"]==config["p"]
        for option in rules["directions"]:
            _verify_stats(option,rules["D"],ref)
        direction = min(rules["directions"],key=_priority)
        assert direction["sign"]==rules["sign"]==config["sign"]
        records = cfg(f"fit{fold}_logs")
        for arm in ("att","mlp"):
            choices = []
            for x in trials:
                if int(x["fold"])!=fold or x["arm"]!=arm:
                    continue
                r = {k:float(x[k]) for k in ("fp","penalty","J","tau")}
                r.update(epoch=int(x["epoch"]),rank=int(x["rank"]),chosen=x["chosen"]=="True",
                         g=ast.literal_eval(x["g"]),ok=x["ok"]=="True",top=float(x["top"]) if x["top"] else None)
                assert x["menu"]==gate and GRID[-r["rank"]]==r["tau"]
                _verify_stats(r,rules["D"],ref)
                choices.append(r)
            epochs = [int(e["epoch"]) for e in records[arm]]
            assert epochs==list(range(1,len(epochs)+1)) and 1<=len(epochs)<=6
            assert len(choices)==len(epochs)*len(GRID)
            assert set((q["epoch"],q["tau"]) for q in choices)=={(ep,tau) for ep in epochs for tau in GRID}
            winner = min(choices,key=_priority)
            assert winner["chosen"] and sum(int(q["chosen"]) for q in choices)==1
            lock = config[arm]
            diag = lock["diagnostic"]
            assert lock["epoch"]==(winner["epoch"] if winner["ok"] else 0)
            assert diag["epoch"]==winner["epoch"] and float(diag["tau"])==winner["tau"]
            check_close([diag["J"],diag["fp"],diag["penalty"]],[winner["J"],winner["fp"],winner["penalty"]])
        menu = gate if config["att"]["epoch"] else "A3"
        assert menu==config["effective_menu"]==config["menu"]
        assert config["graph_status"]==("legacy" if menu=="A3" else "enabled")
        assert config["mlp_status"]==("legacy" if menu=="A3" else "enabled" if config["mlp"]["epoch"] else "rule")
        selected[fold] = dict(gate=gate,menu=menu,graph_epoch=config["att"]["epoch"],
                              mlp_epoch=config["mlp"]["epoch"],mlp_status=config["mlp_status"],
                              percentile=rules["p"],simple_direction=rules["sign"])
    return selected


def _truth_counts():
    samples = official.read("official_samples")
    markers = official.read("official_peak_identity")
    fields = ["point","model","condition","fold","species","sample_id"]
    assert set(markers.status)=={"tp","fp","fn"}
    assert not markers[markers.status!="fp"].duplicated(fields+["truth_cm"]).any()
    assert not markers[markers.status!="fn"].duplicated(fields+["pred_cm"]).any()
    assert (markers.loc[markers.status=="tp","truth_cm"]-markers.loc[markers.status=="tp","pred_cm"]).abs().le(8).all()
    have = markers.groupby(fields+["status"]).size().unstack("status",fill_value=0)
    need = samples[samples.model.isin(official.POLICY)].set_index(fields,verify_integrity=True)
    assert not len(have.index.difference(need.index))
    check_close(need[official.COUNTS],have.reindex(need.index,fill_value=0)[official.COUNTS])
    released = official.read("fourstep_views")
    released = released[released.method=="released"].assign(model="Graph")
    graph = need.loc[need.index.get_level_values("model")=="Graph"]
    cols = ["tp","fp","fn","rmse"]
    check_close(released.set_index(fields)[cols].sort_index(),graph[cols].sort_index())
    # Pin every TP/FN to its reference identity, beyond a total-count check.
    pk = official.read("fourstep_peaks")
    pk = pk.rename(columns={"wavenumber":"truth_cm"}).assign(model="Graph")
    keys = fields+["segment","truth_cm"]
    linked = markers[(markers.model=="Graph") & (markers.status!="fp")].merge(
        pk,on=keys,how="outer",indicator=True,validate="1:1")
    assert len(linked)==2*5*794 and linked._merge.eq("both").all()
    check_close(linked.pred_cm,linked.released_pred)
    return samples,len(markers)


def _table_links():
    """Confirm that versioned paper tables carry the same archived rows."""
    for name in legacy.MAIN[3:]:
        new,old = official.read(name),legacy._read(name)
        assert new.version.eq("Original PhysRoute; retrospective").all()
        pd.testing.assert_frame_equal(new[old.columns],old,check_dtype=False,atol=2e-12,rtol=2e-12)
    mech = official.read(legacy.MAIN[2])
    for panel,file in (("menu_gate","inner_menu_gate"),("fourstep","fourstep_summary"),
                       ("decomposition","fourstep_pairs"),("opportunity","fourstep_opportunity"),
                       ("permutation","official_permutation")):
        expected = official.read(file)
        matched = mech[mech.panel==panel][expected.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(matched,expected,check_dtype=False,atol=2e-12,rtol=2e-12)
    if (T/"action_domain_views.csv").is_file():
        source = official.read("action_domain_views")
        expect = domain._summary(source)
        pd.testing.assert_frame_equal(expect,official.read("SI_action_domain"),
                                      check_dtype=False,atol=2e-12,rtol=2e-12)


def _seals(samples, decisions):
    receipt = cfg("SEALS")
    hashes = {Path(name.replace("\\","/")).as_posix():digest for name,digest in receipt["files"].items()}
    actions = official.read("fourstep_actions")
    index = ["point","i","condition"]
    actions = actions.set_index(index,verify_integrity=True).sort_index()
    assert len(actions)==1600
    assert len(hashes)==8 and receipt["seed"]==2026
    assert receipt["menus"]==[decisions[f]["menu"] for f in range(4)]
    files,calibrations = 0,[]
    for (f,choice) in decisions.items():
        for p,point in enumerate(official.POINTS):
            path = S/f"f{f}_p{point[2:]}.npz"
            name = path.relative_to(R).as_posix()
            assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[name],f"Modified seal: {name}"
            with np.load(path,allow_pickle=False) as a:
                z = {k:a[k] for k in a.files}
            files += 1
            i,c = z["i"],z["c"]
            n = len(i)
            half = z["half"].astype(int)
            valid = cfg(f"formal{f}_{p}_-1_roles")
            assert valid["stream"]==3 and len(set(valid["query_species"]))==22
            assert set(zip(i,c))=={(q,h) for q in valid["query"] for h in range(5)}
            assert len(set(zip(i,c)))==n
            assert np.all(z["fold"]==f) and np.all(z["effective_menu"]==choice["menu"])
            assert np.array_equal(i,z["fs_i"]) and np.array_equal(c,z["fs_c"])
            assert np.array_equal(z["fs_y4"],z["Graph_y"]) and np.array_equal(z["fs_slot"],z["Graph_slot"])
            available = z["fs_orig_legal"]
            assert np.array_equal(z["D_y"],z["fs_orig"][np.arange(n),available.argmax(1)])
            assert np.isfinite(z["risk"]).all() and np.isfinite(z["risk_cut"]).all()
            for label in ["Graph","MLP","Rule",*official.PERM]:
                assert z["legal"][np.arange(n),z[label+"_slot"]].all()
            y2,y4 = z["fs_y2"].astype(float),z["fs_y4"].astype(float)
            expected = z["fs_orig"][np.arange(n), np.array([0,1,1,1,2,2,2])[z["Graph_slot"]]]
            assert np.array_equal(y2,expected)
            norm = (y2**2).sum(1)
            scale = np.divide((y2*y4).sum(1),norm,out=np.zeros(n),where=norm>0)
            check_close(scale,z["fs_scale"])
            check_close(scale[:,None]*y2,z["fs_y3"])
            idx = pd.MultiIndex.from_arrays([np.repeat(point,n),i,COND[c]],names=index)
            check = actions.loc[idx]
            assert check.fold.eq(f).all() and np.array_equal(check.half,half)
            assert check.menu.eq(choice["menu"]).all()
            for flag in ("slot","first","best","scale","rho","zero_norm","background",
                         "available","opportunity","released_beyond","raw_available","raw_opportunity"):
                check_close(check[flag],z["fs_"+flag],flag)
            methods = samples[(samples.point==point) & (samples.fold==f)].set_index(
                ["model","sample_id","condition"],verify_integrity=True)
            assert len(methods)==n*(len(official.POLICY)+len(official.PERM))
            for model in (*official.POLICY,*official.PERM):
                arm = official.PREFIX.get(model,model)
                if arm=="MatchedSimple":
                    arm = "Graph" if choice["menu"]=="A3" else choice["menu"]
                ids = pd.MultiIndex.from_arrays([np.repeat(model,n),check.sample_id,COND[c]],names=methods.index.names)
                m = methods.loc[ids]
                assert np.array_equal(m.slot,z[arm+"_slot"])
                assert np.array_equal(m.half,half) and np.array_equal(m.species,check.species)
                assert np.array_equal(m.edited,(z[arm+"_y"]!=z["D_y"]).any(1))
                assert np.array_equal(m.changed_spectrum,(z[arm+"_y"]!=z["Graph_y"]).any(1))
                assert np.array_equal(m.changed_slot,z[arm+"_slot"]!=z["Graph_slot"])
                assert np.isfinite(z[arm+"_y"]).all() and z[arm+"_y"].shape==(n,625)
                if model in official.PERM:
                    assert np.array_equal(m.permuted,z[arm+"_permuted"])
            if choice["menu"]=="A3":
                assert all(np.array_equal(z["Graph_y"],z[f"fs_y{j}"]) for j in (1,2,3))
                assert np.array_equal(z["Graph_y"],z["MLP_y"])
            else:
                for h in (0,1):
                    role = cfg(f"cal{f}_{p}_{h}_roles")
                    assert role["stream"]==2 and role["destination_half"]==h
                    assert role["library"]==valid["library"]
                    assert len(set(role["query_species"]))==11
                    assert set(role["query"])==set(i[half!=h])
                    assert not set(role["query_species"]).intersection(check.species[half==h])
                    calibrations.extend(_calibration(f,p,h,z))
    assert files==8
    return dict(verified_sha256=files,views=len(actions),calibrations=calibrations)


def _calibration(f,p,h,z):
    record = cfg(f"cal{f}_{p}_{h}")
    assert record["destination"]==h and np.all(z["effective_menu"]==record["menu"])
    check_close(z["q66"],float(record["q"]))
    ix = np.flatnonzero(z["half"]==h)
    out = []
    for arm in ("att","mlp"):
        lock = record[arm]
        opts = lock["options"]
        if not opts:
            assert arm=="mlp" and not cfg(f"lock{f}")["mlp"]["epoch"]
            continue
        assert sorted(float(t["tau"]) for t in opts)==GRID
        for t in opts:
            _verify_stats(t,record["D"],record["ref"],cap=(1.30,1.)[p])
        feasible = [t for t in opts if t["ok"]]
        if feasible:
            selected = min(feasible,key=_priority)
            tau = float(selected["tau"])
            assert tau==float(lock["tau"]) and lock["status"]!="no_feasible_tau"
            assert (lock["status"]=="selected_inf")==np.isinf(tau)
        else:
            assert lock["status"]=="no_feasible_tau"
            assert np.isposinf(float(lock["tau"]))
        label = "Graph" if arm=="att" else "MLP"
        best = z[label+"_best"][ix]
        ref = z["Rule_slot"][ix]
        tau = z[label+"_tau"][ix]
        assert np.all(tau==float(lock["tau"]))
        scores = z[label+"_S"][ix]
        valid = z["legal"][ix]
        rows = np.arange(len(ix))
        assert np.isfinite(scores[valid]).all() and valid[rows,best].all() and valid[rows,ref].all()
        assert np.array_equal(scores[rows,best],np.max(np.where(valid,scores,-np.inf),axis=1))
        gap = scores[rows,best]-scores[rows,ref]
        assert np.array_equal(z[label+"_slot"][ix],np.where(gap>tau,best,ref))
        why = np.where(gap>tau,"switch",np.where(best==ref,"reference","below_tau"))
        if lock["status"]!="selected":
            why = np.repeat(lock["status"],len(ix))
        assert np.array_equal(z[label+"_reason"][ix],why)
        out.append(dict(fold=f,point=official.POINTS[p],destination_half=h,arm=arm,
                        tau=str(lock["tau"]),status=lock["status"]))
    return out


def replay():
    original = legacy.replay()
    gates = oracle.replay()
    fitted = locks(gates)
    samples,identities = _truth_counts()
    seals = _seals(samples,fitted)
    relative = fourstep.replay()
    results = official.replay()
    _table_links()
    return dict(verified=True,version="PhysRoute-Former-DAPOM-Final",
                evidence_start="Archived counts and identities; no refitting or spectrum rescoring",
                original=original,inner=fitted,seals=seals,peak_identity_rows=identities,
                relative_degraded_views=relative,official=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true",help="Also write reports/CPU_REPLAY.json")
    args=parser.parse_args()
    if not __debug__:
        raise SystemExit("Use Python without -O: verification relies on assertions.")
    result = replay()
    if args.save:
        official.dump(R/"reports"/"CPU_REPLAY.json",result)
    print(json.dumps(result,indent=2,allow_nan=False,default=lambda x:x.item()))
