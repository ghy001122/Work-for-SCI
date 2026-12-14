"""Replay the measured-domain internal scoring in a temporary directory.

Historical comparisons use their archived ledgers. No optimization, external
target access or writes to the evidence directory are needed.
"""
import contextlib
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import tempfile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import aggregate
import score
import shape
import render
from roles import base

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
CFG = ROOT / "configs"


def config(name):
    return json.loads((CFG / name).read_text(encoding="utf-8-sig"))


def check_seals():
    items = config("SEALS.json")["files"]
    assert set(items) == {f"pub{f}_{p}.npz" for f in range(4) for p in range(2)}
    old = ROOT.parent / "physroute-former-20261213/cache"
    for name, digest in items.items():
        path = ROOT / "sealed" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        with np.load(path, allow_pickle=False) as z, np.load(old / name, allow_pickle=False) as a:
            for field in ("i", "c", "ys"):
                np.testing.assert_array_equal(z[field], a[field])
            np.testing.assert_array_equal(z["idx"], a["neural"])
            np.testing.assert_array_equal(z["anchor"], a["ys"][np.arange(200), a["neural"]])
            for model in ("PSG", "MLP", "Det", "Swap0", "Swap1", "Swap2"):
                for budget in ("near", "strict"):
                    tag = model + "_" + budget
                    assert np.array_equal(z[tag + "_y"], z["anchor"])
                    assert not z[tag + "_accepted"].any()
    return len(items)


def read_csv(path):
    return pd.read_csv(path, low_memory=False, float_precision="round_trip")


def compare(file, folder):
    source = TABLES / file
    if file == "peak_actions.csv":
        source = TABLES / (file + ".gz")
    rebuilt = folder / file
    # Exact bytes are a fast path. Numeric comparisons retain row order,
    # field names, empty cells and the number of rows on other platforms.
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rb") as a, rebuilt.open("rb") as b:
        if hashlib.file_digest(a, "sha256").digest() == hashlib.file_digest(b, "sha256").digest():
            with rebuilt.open("r", encoding="utf-8-sig", newline="") as rows:
                return sum(1 for _ in csv.reader(rows)) - 1
    left, right = read_csv(source), read_csv(rebuilt)
    pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=False,
                                  rtol=1e-10, atol=1e-12, obj=file)
    return len(left)


def replay_validation(out):
    changes = []
    caps = []
    for f in range(4):
        lock = config(f"lock{f}.json")
        if lock["PSG"]["enabled"]:
            v = base.read(ROOT / "cache" / f"val{f}_m1.npz")
            for method in ("PSG", "MLP"):
                opt = lock[method]
                if not opt["enabled"]:
                    continue
                assert opt["stage"] == "A"
                pr = base.read(ROOT / "cache" / f"val{f}_{method}_e{opt['epoch']}.npz")
                for j, i in enumerate(v["i"]):
                    y, accept, _ = render.release(v["anchor"][j], pr["mu"][j], v["w"][j],
                                                 pr["area"][j], pr["score"][j], opt["tau"], v["valid"][j])
                    if not accept.any():
                        assert np.array_equal(y, v["anchor"][j])
                        continue
                    truth = base.truth(int(i))
                    old, h0, _ = render.score(truth, v["anchor"][j])
                    new, h1, _ = render.score(truth, y)
                    for q in np.flatnonzero(accept):
                        donors = v["donor"][j, v["member_ok"][j, q]]
                        changes.append(dict(
                            fold=f, method=method, split="validation only", sample_id=v["ids"][j],
                            species=base.corpus()["species"][i], condition=base.COND[v["c"][j]],
                            family=q, center=v["mu"][j,q], mu=pr["mu"][j,q], area=pr["area"][j,q],
                            score=pr["score"][j,q], threshold=opt["tau"],
                            donors=";".join(base.corpus()["ids"][donors]),
                            gained=";".join(f"{t}:{h1[t]}" for t in h1.keys()-h0.keys()),
                            netTP=new[0]-old[0], netFP=new[1]-old[1]))
        for p, point in enumerate(("fp130", "fp100")):
            z = base.read(ROOT / "sealed" / f"pub{f}_{p}.npz")
            for h in (0, 1):
                rows = z["half"] == h
                cal = config(f"cal{f}_{p}_{h}.json")
                for method in ("PSG", "MLP", "Det"):
                    for budget in ("near", "strict"):
                        tag = method + "_" + budget
                        threshold = float(cal[method][budget]["tau"])
                        assert np.all(z[tag + "_tau"][rows] == threshold)
                        scores = z[method + "_score"][rows][z["valid"][rows]]
                        enabled = lock[method]["enabled"]
                        caps.append(dict(
                            fold=f, point=point, dest=h, method=method, budget=budget,
                            views=int(rows.sum()), active=enabled, tau=threshold,
                            max_score=scores.max() if enabled else None, candidates=len(scores),
                            passed=int((scores >= threshold).sum()), accepted=int(z[tag+"_accepted"][rows].sum())))
    pd.DataFrame(changes).to_csv(out / "validation_edits.csv", index=False)
    pd.DataFrame(caps).to_csv(out / "release_counts.csv", index=False)


def rebuild(temp):
    counts = check_seals()
    out, cfg = temp / "tables", temp / "configs"
    out.mkdir()
    cfg.mkdir()
    # The new inference and evaluation records must be produced from the seals.
    # The supervised precheck, timings and published legacy transfer rows are inherited.
    for name in ("precheck", "precheck_sources", "timing2"):
        shutil.copyfile(TABLES / (name + ".csv"), out / (name + ".csv"))
    score.T = aggregate.T = shape.T = out
    aggregate.K = cfg
    shape.K = cfg
    shutil.copyfile(CFG / "SEALS.json", cfg / "SEALS.json")
    replay_validation(out)
    score.run()
    aggregate.run()
    decision = json.loads((cfg/"verdict.json").read_text("utf-8-sig"))
    assert decision == config("verdict.json")
    shape.run()
    runpy.run_path(str(ROOT/"src/tables.py"), init_globals={"OUT_TABLES": out})
    rows = {p.name: compare(p.name, out) for p in sorted(out.glob("*.csv"))
            if p.stem not in ("precheck", "precheck_sources", "timing2")}
    assert {"Table1_clean.csv","Table2_degraded.csv","Table3_mechanism.csv","Table4_coverage.csv",
            "samples.csv","paired.csv","peak_changes.csv","peak_actions.csv"}.issubset(rows)
    return {"verified": True, "sealed_files": counts, "decision": decision["selection"],
            "A": decision["A"], "B": decision["B"], "tables": len(rows), "rows": rows,
            "scope": "Re-detected internal peaks. Inherited precheck, timing and historical control/transfer ledgers."}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for verification.")
    with tempfile.TemporaryDirectory(prefix="psg-") as tmp, contextlib.redirect_stdout(io.StringIO()):
        result = rebuild(Path(tmp))
    print(json.dumps(result, indent=2))
