"""Re-detect peaks from frozen predictions. Internal panels only, no model imports."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import math

import numpy as np
from frozen.frozen_geometry import Truth, RAMAN

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / "rpa-former-20261212/cache/inputs2026.npz"
SHA = "4f7afd6595f3f0bdc1ef5483d9b35642a2994d59d631af82f8825d1cc5dc5ae8"
CORE = "clean mask10 mask25 snr20 snr10".split()
STRESS = "Low05 Low15 Low20 Mid10 High10 SNR15 Mask10+20 SNR26 SNR27 SNR28".split()
PANEL = "W Wplus MLP StageA SpectroFlow".split()


def rows(name):
    with (ROOT / "tables" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as fh:
        yield from csv.DictReader(fh)


def retrieval(ref, f, indices, spectra):
    # The original assay restricts the gallery to one non-query panel per fold.
    g = np.flatnonzero((ref["fold"] == f) & ~ref["gallery_query"])
    g = g[np.argsort(ref["species"][g], kind="stable")]
    mask = ref["ym"][g].all(0)
    lib = ref["y"][g][:, mask].astype(float)
    lib /= np.linalg.norm(lib, axis=1)[:, None]
    pred = spectra[:, mask].astype(float)
    best = g[(pred @ lib.T).argmax(axis=1)]
    return (np.linalg.norm(pred, axis=1) > 0) & (ref["species"][best] == ref["species"][indices])


def main():
    if not __debug__:
        raise RuntimeError("Use normal Python without -O")
    assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == SHA
    with np.load(REFERENCE, allow_pickle=False) as data:
        ref = {k: data[k] for k in ["ids", "species", "fold", "gallery_query", "y", "ym"]}
    truths = [Truth(y, m) for y, m in zip(ref["y"], ref["ym"])]
    core = {(int(r["i"]), r["condition"], r["model"]): r for r in rows("views")}
    stress = {(int(r["i"]), r["unit"], int(r["repeat"]), r["model"]): r
              for r in rows("stress_views") if r["model"] in PANEL}
    ids = defaultdict(dict)
    for r in rows("identities"):
        ids[int(r["i"]), r["condition"]][int(r["nu"])] = r
    models = sorted(set(k[-1] for k in core))
    assert len(models) == 18 and len(core) == 14400 and len(stress) == 11200
    n_main = n_extra = n_core = n_hit = 0
    worst = 0.0
    for f in range(4):
        for is_stress in [False, True]:
            file = ("stress" if is_stress else "f") + str(f) + ".npz"
            with np.load(ROOT / "sealed" / file, allow_pickle=False) as z:
                ix, c = z["i"], z["c"]
                rep = z["repeat"] if is_stress else np.zeros(len(ix), int)
                for model in (PANEL if is_stress else models):
                    y = z["y" if model == "SpectroFlow" else model]
                    assert y.shape == (len(ix), 625) and np.isfinite(y).all() and y.min() >= -1e-6
                    if not is_stress:
                        top = retrieval(ref, f, ix, y)
                    for j, i in enumerate(ix):
                        t = truths[i]
                        (tp, fp, err), hits, extra = t.evaluate(y[j], True)
                        n_truth = sum(len(x) for _, _, x in t.sections)
                        if is_stress:
                            r = stress.pop((i, STRESS[c[j]], rep[j], model))
                            assert n_truth == int(r["fn"]) + tp
                            assert (tp + fp == 0) == (r["zero_rate"] == "True")
                            n_main += int(c[j] < 7)
                            n_extra += int(c[j] >= 7)
                        else:
                            cond = CORE[c[j]]
                            r = core.pop((i, cond, model))
                            assert n_truth == int(r["truth"]) and j == int(r["row"])
                            assert (tp + fp == 0) == bool(int(r["zero"]))
                            if ref["gallery_query"][i]:
                                assert float(r["top1"]) == int(top[j])
                            else:
                                assert not r["top1"]
                            raw = ids[i, cond]
                            assert set(raw) == {int(RAMAN[p]) for _, _, peaks in t.sections for p in peaks}
                            assert dict(hits) == {nu: int(v[model]) for nu, v in raw.items() if int(v[model])}
                            assert ";".join(map(str, extra)) == r["unmatched"]
                            assert ";".join(str(p) for _, p in hits) == r["matched"]
                            n_core += 1
                            n_hit += len(hits)
                        assert ref["fold"][i] == f == int(r["fold"])
                        assert ref["ids"][i] == r["specimen"] and ref["species"][i] == r["species"]
                        assert (tp, fp) == (int(r["tp"]), int(r["fp"]))
                        worst = max(worst, abs(math.sqrt(err) - float(r["rmse"])))
    assert not core and not stress and worst < 1e-10
    assert (n_core, n_main, n_extra) == (14400, 8800, 2400)
    print("PASS. Core rows, matched assignments, main stress rows, diagnostic rows, max RMSE error")
    print(n_core, n_hit, n_main, n_extra, worst)


if __name__ == "__main__":
    main()
