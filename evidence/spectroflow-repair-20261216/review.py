"""Standard-library checks for the public SF-Repair-01 release. Run without -O."""
from pathlib import Path
from collections import Counter
from itertools import product
import operator
import csv
import hashlib
import json
import math
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
T = ROOT / "tables"
PREVIOUS = ROOT.parent / "spectroflow-20261216"


def data(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def rows(name):
    p = name if isinstance(name, Path) else T / (name + ".csv")
    with p.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def one(records, **terms):
    matches = [r for r in records if all(r[k] == str(v) for k, v in terms.items())]
    assert len(matches) == 1, terms
    return matches[0]


def same(a, b):
    assert abs(float(a) - float(b)) < 1e-10, (a, b)


def verify_files():
    manifest = rows("manifest")
    paths = set()
    for r in manifest:
        p = (ROOT / r["path"]).resolve()
        assert ROOT in p.parents and p.is_file() and p not in paths, p
        assert p.stat().st_size == int(r["bytes"]), p
        assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], p
        paths.add(p)
    for r in rows(ROOT / "claims.csv"):
        for s in r["primary_sources"].split("|"):
            assert (ROOT / s).resolve() in paths, s
    sealed = data(ROOT / "SEALED.json")["archives"]
    index = data(ROOT / "archive_index.json")
    assert index.keys() == sealed.keys() and len(index) == 37
    assert sum(x["count"] for x in sealed.values()) == 8394
    intact = 0
    for k, meta in index.items():
        p = ROOT / meta["path"]
        assert p.resolve() in paths and p.stat().st_size == meta["stored_bytes"]
        if p.name == k + ".npz":
            assert hashlib.sha256(p.read_bytes()).hexdigest() == sealed[k]["sha256"]
            intact += 1
    assert intact == 5
    print("Verified", len(paths), "files and 5 direct seals. src/replay.py decodes all 37.")


def verify_locks():
    settings = data(ROOT / "configs/actual.json")
    assert settings["id"] == "SF-Repair-01" and settings["seeds"] == [2026, 2027, 2028]
    traces = rows("training")
    assert len(traces) == len(set((r["scope"],r["arch"],r["seed"]) for r in traces)) == 66
    for r in traces:
        base = ROOT / "runs" / r["scope"] / (r["arch"] + "_" + r["seed"])
        z = data(base.with_suffix(".json"))
        assert base.with_suffix(".pt").is_file() and z["seed"] == int(r["seed"])
        assert z["attention"] == (r["arch"] == "Repair")
        assert z["epochs"] == len(z["trace"]) == 24
        assert all(all(map(math.isfinite,t)) and t[-1] > 0 for t in z["trace"])
        assert float(r["updated_norm_sum"]) > 0 and float(r["min_gradient"]) > 0
        for k in ("parameters","legal","known","n"):
            same(r[k], z[k])
    modes = []
    for f, arch in product(range(5), ("Repair","MLP")):
        a = data(ROOT / "locks" / f"f{f}.json")[arch]
        assert len(a["grid"]) == 13
        best = max(a["grid"], key=lambda r:(r["utility"], -r["n_actions"],
                                            r["mode"]=="KEEP", r["mode"]=="ADD"))
        assert a["lock"] == {k:best[k] for k in ("mode","cut")}
        if arch == "Repair":
            modes.append(a["lock"]["mode"])
    assert modes == ["JOINT"]*3 + ["KEEP"]*2
    print("66 training traces, 130 recorded inner choices. Repair folds and deployment", modes)


def verify_targets():
    previous = rows(PREVIOUS / "tables/targets.csv")
    copied = rows(ROOT / "input/context/targets_original.csv")
    results = rows("targets")
    assert len(results) == len(previous) == len(copied) == 29
    core, stress, fixed, recovered, external, voi = map(rows, (
        "performance","stress_paired","g3_fixed_summary","recovered","external_scores","voi"))
    passed = Counter()
    for r in results:
        k = r["metric"]
        key = dict(goal=r["goal"], metric=k, level=r["level"])
        a, b = one(previous, **key), one(copied, **key)
        assert a["operator"] == b["operator"] == r["operator"]
        assert a["status"] == b["history_status"] == r["history_status"]
        for x in (b, r):
            same(a["target"], x["target"])
            same(a["result"], x["history_value"])
        if r["goal"] == "G1":
            c, field = k.split("_",1)
            val = one(core, model="Repair", condition=c)[field]
        elif r["goal"] == "G2":
            val = one(stress, method="Repair", unit="four_category", metric="f1",
                      control=k.split("_")[-1])["delta"]
        elif r["goal"] == "G3":
            val = (sum(t["model"] == "Repair" for t in recovered) if k == "released_distinct"
                   else one(fixed, arm=k.split("_")[-1])["gained"])
        elif r["goal"] == "G4":
            cohort = k.split("_")[-1]
            val = one(external, model="Repair", cohort=cohort, wavelength=0)["macro_f1"]
            if k.startswith("exceed_"):
                same(one(external, model=k.split("_")[1], cohort=cohort, wavelength=0)["macro_f1"],
                     r["target"])
        else:
            assert r["goal"] == "G5"
            slots = 40 if k.startswith("25pct") else int(k.split("_")[0])
            v = one(voi, predictor="Repair", queue="refit", condition="four", arm="complete",
                    policy="joint", k_per160=slots)
            val = v["delta_f1" if "F1" in k else k[6:]]
        same(val, r["value"])
        same(float(val)-float(r["target"]), r["delta_target"])
        same(float(val)-float(a["result"]), r["delta_history"])
        ok = {"<=":operator.le, ">=":operator.ge, ">":operator.gt}[a["operator"]](float(val),float(a["target"]))
        assert r["status"] == ("PASS" if ok else "FAIL"), key
        passed[r["level"]] += int(ok)
    assert passed == {"primary":7, "stretch":1}
    assert Counter(r["level"] for r in results) == {"primary":20,"stretch":9}
    print("All 29 historical criteria and outcomes checked. 7/20 primary and 1/9 stretch passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    verify_files()
    verify_locks()
    verify_targets()
    subprocess.run([sys.executable, "-I", "-B", str(ROOT/"src/voi_verify.py")], check=True)
    print("PASS. This check does not run inference or detect peaks.")
