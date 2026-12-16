"""Read-only CPU replay from the public SpectroFlow donor features and SF-Repair-01 locks."""
import os
for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

import sys
import json
import csv
from functools import lru_cache
import numpy as np
import torch
from archives import ROOT, load_prediction
from bank.bank_features import scope_mask
from bridge import build, output
from selection import predict
from train_core import infer
from anchor.anchor import fallback_d

torch.set_num_threads(1)
HISTORY = ROOT.parent / "spectroflow-20261216"
SEEDS = (2026, 2027, 2028)


def read(path, keys=None):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in (keys or data.files)}


def read_panel(name):
    panel = read(ROOT / "inputs" / (name + ".npz"))
    if not name.endswith("_window"):
        directory = HISTORY / "inputs" / name
        panel.update(read(directory / "shared.npz", "i c x m bases context panel width".split()))
        panel.update(read(directory / "a0.npz", ["nu","valid","family"]))
    return panel


def roster():
    with (ROOT / "tables/views.csv").open(encoding="utf-8-sig",newline="") as h:
        subset = {int(r["i"]):(r["species"],int(r["fold"])) for r in csv.DictReader(h)
                  if r["condition"] == "clean" and r["model"] == "S"}
    assert set(subset) == set(range(160))
    species, column = np.unique([subset[i][0] for i in range(160)], return_inverse=True)
    assert len(species) == 88
    return column, np.array([subset[i][1] for i in range(160)])


@lru_cache(maxsize=30)
def weights(scope, arch, seed):
    path = ROOT / "runs" / scope / f"{arch}_{seed}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    t = scope[1:]
    expected = ["t"+t.replace(q,"")+"_q"+q+("_oof" if len(t)==4 else "") for q in t]
    assert state["names"] == expected and state["schema"] == "bank_rates_v1"
    assert state["attention"] == (arch == "Repair") and state["seed"] == seed
    return state


def check(name):
    scope, query, *suffix = name.split("_")
    f = int(query[1:])
    lock = json.loads((ROOT / "locks" / f"f{f}.json").read_text(encoding="utf-8-sig"))
    p = load_prediction(name)
    a = read_panel(name)
    assert np.array_equal(a["i"],p["i"]) and np.array_equal(a["c"],p["c"])
    sp, folds = roster()
    fit = a["fit"]
    assert set(fit) == set(np.flatnonzero(np.isin(folds,list(map(int,scope[1:])))))
    assert np.isin(a["source"][a["source"] >= 0], fit).all()
    eligible = scope_mask(sp[fit], 88, excluded=[] if f == 4 else sp[a["i"]])
    # Smooth is a frozen prediction-side input. build also checks its formula.
    a["smooth"] = p["S"]
    block, anchor, menus = build(a, eligible, float(a["amp"]))
    for k in ("legal","is_alt"):
        np.testing.assert_array_equal(block[k],p[k])
    if not name.endswith("_window"):
        base = "external" if f == 4 else ("stress" if suffix else "f") + str(f)
        prev = read(HISTORY / "sealed" / (base + ".npz"), ["act","i","c","StageA","y"])
        for k in ("i","c"):
            assert np.array_equal(p[k],prev[k])
        assert np.array_equal(p["old"],prev["y"])
        parents = a["bases"][np.arange(len(anchor)),prev["act"]//25]
        guard, mask = fallback_d(prev["y"],parents,a["bases"][:,6],anchor,
                                 a_add=prev["act"]%25!=0,b_changed=np.any(prev["StageA"]!=prev["y"],1))
        assert np.array_equal(guard,p["guard"]) and np.array_equal(mask,p["guard_mask"])
    worst = 0.
    for arch in ("Repair","MLP"):
        scores = np.stack([infer(weights(scope,arch,seed),block) for seed in SEEDS])
        delta = np.abs(scores - p["logits_"+arch])
        assert np.isfinite(delta).all() and delta.max() < 1e-4, (name,arch,delta.max())
        worst = max(worst,float(delta.max()))
        mean = scores.mean(0,dtype=np.float64)
        keys = [(arch,"lock",mean), ("probe" if arch=="Repair" else "MLPprobe","probe",mean)]
        keys.extend((("seed" if arch=="Repair" else "MLPseed")+str(seed),"lock",v)
                    for seed,v in zip(SEEDS,scores))
        for key, params, logits in keys:
            choice = predict(*logits,block["legal"],block["is_alt"],lock[arch][params])
            np.testing.assert_array_equal(choice,p["pick_"+key])
            np.testing.assert_array_equal(output(anchor,menus,choice),p[key])
    if f == 4:
        assert lock["Repair"]["lock"]["mode"] == "KEEP" and np.array_equal(anchor,p["Repair"])
    summary = (len(anchor),int(block["legal"].sum()),int((p["pick_Repair"]>=0).sum()),worst)
    print(name,"views, legal edits, Repair changes, max logit error",summary,flush=True)
    return summary


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    names = sorted(p.stem for p in (ROOT / "inputs").glob("t*.npz"))
    assert len(names) == 13
    chosen = sys.argv[1:] or names
    assert set(chosen) <= set(names)
    results = [check(n) for n in chosen]
    print("PASS. Matched all 10 policy, probe and seed outputs per row.",
          "Rows",sum(z[0] for z in results),"edits",sum(z[1] for z in results),
          "max logit error",max(z[3] for z in results))


if __name__ == "__main__":
    main()
