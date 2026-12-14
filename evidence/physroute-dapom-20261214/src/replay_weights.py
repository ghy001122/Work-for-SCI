"""CPU-only verification from original expert curves and DAPOM refit weights.

Rebuild G7/H7, compare all sealed release decisions including the six controls.
The donor witness aggregates and physical candidates are frozen inputs.
No fallback training or new calibration is implemented here.
"""
import hashlib
import json
from pathlib import Path

import os
# Keep the MKL runtime sequential on Windows when using the CPU torch wheel.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch
import numpy as np

import actions
import features
import learn
import lock
import preforward

ROOT = Path(__file__).resolve().parents[1]


def load(path, keys=None):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files if keys is None or name in keys}


def config(name):
    return json.loads((ROOT / "configs" / (name + ".json")).read_text("utf-8-sig"))


def same(actual, expected, label):
    assert np.array_equal(actual, expected), label


def verify_arm(f, p, arm, x, z, bank, b, sealed, recipe, ref, species):
    name = {"att": "Graph", "mlp": "MLP"}[arm]
    epoch = recipe[arm]["epoch"]
    path = ROOT / "checkpoints" / f"f{f}_{arm}_final_e{epoch}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sig = ck["signature"]
    assert (sig["seed"], sig["n_species"], sig["purpose"]) == (2026, 66, "refit")
    assert ck["graph"] == arm and ck["epoch"] == epoch
    assert set(sig["sample"]) == set(config(f"formal{f}_{p}_-1_roles")["fit"])
    model = learn.Router(arm)
    model.load_state_dict(ck["weights"], strict=True)
    model.eval()
    tau = np.array([float(config(f"cal{f}_{p}_{h}")[arm]["tau"]) for h in (0, 1)])[sealed["half"]]
    same(tau, sealed[name + "_tau"], "opposite-half threshold")
    scorefile = ROOT / "cache" / f"formal{f}_{p}_-1_{arm}_e{epoch}_scores.npz"
    stored = load(scorefile)
    for k in ("i", "c"):
        same(z[k], stored[k], k)
    same(stored["legal"], x["action_legal"], "legal")
    panels = [(name, "normal", x)]
    if arm == "att":
        for label, kind in [("Query", "query"), ("Vote", "votes")]:
            for j in range(3):
                tag = label + str(j)
                alt, moved = learn.permuted(x, z["c"], species, kind, j, f=f)
                same(moved, stored[tag + "_by_expert"], tag)
                same(moved.any(1), sealed[tag + "_permuted"], tag)
                panels.append((tag, tag, alt))
    errors = []
    for label, key, data in panels:
        inputs, _ = learn.transform(data, "cpu", ck["stats"])
        result = learn._predict(model, inputs)
        score = result["S"]
        np.testing.assert_allclose(score, stored[key], atol=1e-5, rtol=1e-5)
        errors.append(float(np.max(np.abs(score - stored[key]))))
        best, gap = lock.best(bank, b, score, ref)
        slot = np.where(gap > tau, best, ref)
        same(slot, sealed[label + "_slot"], label)
        same(bank[b + "_y"][np.arange(len(ref)), slot], sealed[label + "_y"], label)
        if key == "normal":
            same(stored[key], sealed[name + "_S"], "scores at release")
            same(best, sealed[name + "_best"], "best before protection")
            for field in ("S_op", "R"):
                np.testing.assert_allclose(result[field], stored[field], atol=1e-5, rtol=1e-5)
            if arm == "att":
                k, d = lock.best(bank, b, score, ref, True)
                same(np.where(d > tau, k, ref), sealed["fs_first"], "zero-only decision")
    return dict(fold=f, point=("fp130", "fp100")[p], arm=name, epoch=epoch,
                decisions=len(ref), control_decisions=len(ref)*(len(panels)-1),
                switches=int(np.sum(sealed[name + "_slot"] != ref)),
                max_abs_score_error=max(errors))


def verify():
    torch.set_num_threads(1)
    receipt = config("SEALS")
    assert len(receipt["files"]) == 8
    records = []
    fallbacks = formal = 0
    info = features.outer_ir()
    synthetic = actions.selftest()
    assert synthetic["pass_all"] and synthetic["tests"] == config("boundary")["tests"]
    for f, menu in enumerate(receipt["menus"]):
        recipe = config(f"lock{f}")
        assert recipe["menu"] == menu
        for p, number in enumerate((130, 100)):
            path = ROOT / "sealed" / f"f{f}_p{number}.npz"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["files"][path.relative_to(ROOT).as_posix()]
            sealed = load(path)
            z = load(features.OLD / "cache" / f"pub{f}_{p}.npz", (*preforward.FIELDS, "neural"))
            witness = load(ROOT / "cache" / f"formal{f}_{p}_-1_votes.npz")
            for k in ("i", "c"):
                same(z[k], sealed[k], k)
                same(z[k], witness["_" + k], k)
            assert witness["_menu"].item() == recipe["menu_gate"]
            same(info["half"][z["i"]], sealed["half"], "half")
            assert (info["fold"][z["i"]] == f).all()
            rows = np.arange(len(z["i"]))
            assert len(rows) == 200
            formal += len(rows)
            bank = actions.generate(z)
            b = "H" if menu == "H7" else "G"
            same(bank[b + "_legal"], sealed["legal"], "legal bank")
            same(z["ys"], sealed["fs_orig"], "zero-action spectra")
            ref = lock.rule(z, bank, sealed["q66"])
            for tag, key, idx in [
                ("Rule", "G", ref),
                ("G7", "G", lock.simple(z, bank, ref, recipe["sign"])),
                ("H7", "H", lock.simple(z, bank, ref, recipe["sign"], witness["v"])),
            ]:
                same(idx, sealed[tag + "_slot"], tag)
                same(bank[key + "_y"][rows, idx], sealed[tag + "_y"], tag)
            raw = (bank["H_type"] == 2) & bank["H_legal"] & ~bank["H_any"]
            same(raw.any(1), sealed["fs_raw_opportunity"], "H7 beyond any threshold")
            same(raw.any(1) & (menu == "H7"), sealed["fs_opportunity"], "eligible opportunity")
            if menu == "A3":
                for tag in ("Graph", "MLP"):
                    same(actions.ZERO[z["neural"]], sealed[tag + "_slot"], "archived fallback")
                    same(z["ys"][rows, z["neural"]], sealed[tag + "_y"], tag)
                fallbacks += len(rows)
                continue
            x = features.build(z, bank, f, "formal", menu, votes=witness["v"])
            for arm in ("att", "mlp"):
                records.append(verify_arm(f, p, arm, x, z, bank, b, sealed, recipe, ref,
                                          info["species"][z["i"]]))
    total = sum(r["decisions"] for r in records)
    controls = sum(r["control_decisions"] for r in records)
    assert (formal, fallbacks, total, controls) == (1600, 800, 1600, 4800)
    return dict(verified=True, checkpoints=4, formal_views=formal, shared_fallback_views=fallbacks,
                refit_decisions=total, permutation_decisions=controls, detailed=records,
                inputs="Public PhysRoute expert components, archived witness votes, IR, locked thresholds and refits")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions.")
    print(json.dumps(verify(), indent=2, allow_nan=False))
