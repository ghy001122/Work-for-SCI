"""Re-detect peaks from frozen predictions. Internal panels only, no model imports."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import math

import numpy as np
from archives import load_prediction
from frozen_geometry import Truth, RAMAN

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / "rpa-former-20261212/cache/inputs2026.npz"
SHA = "4f7afd6595f3f0bdc1ef5483d9b35642a2994d59d631af82f8825d1cc5dc5ae8"
CORE = "clean mask10 mask25 snr20 snr10".split()
STRESS = "Low05 Low15 Low20 Mid10 High10 SNR15 Mask10+20 SNR26 SNR27 SNR28".split()
HIST = ROOT.parent / "spectroflow-20261216"
EXPERTS = "Q1 Q2 R P R2 G7 D R1".split()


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
        ref = {k: data[k] for k in ["ids", "species", "fold", "gallery_query", "y", "ym", "B"]}
    truths = [Truth(y, m) for y, m in zip(ref["y"], ref["ym"])]
    bg_path = REFERENCE.parent / "history_clean_p0.npz"
    assert hashlib.sha256(bg_path.read_bytes()).hexdigest() == "0349f7078e069f4c55a5a3229aa78226333c5842f60cbc45353e0bdc7b911ea5"
    with np.load(bg_path, allow_pickle=False) as bg_file:
        bg = bg_file["B_G"]
    for stress in (False, True):
        tag = "stress_" if stress else ""
        observations = {(int(r["fold"]), int(r["row"]), r["model"]): r for r in rows(tag+"views")}
        models = sorted(set(k[-1] for k in observations))
        assert len(observations) == (62720 if stress else 20960)
        identities = defaultdict(dict)
        for r in rows(tag+"identities"):
            identities[int(r["fold"]),int(r["row"])][int(r["reference_cm" if stress else "nu"])] = r
        worst = 0.
        n = hits = 0
        for f in range(4):
            name = "t"+"0123".replace(str(f),"")+"_q"+str(f)+("_stress" if stress else "")
            z = load_prediction(name)
            ix, c = z["i"], z["c"]
            with np.load(HIST/"sealed"/(("stress" if stress else "f")+str(f)+".npz"), allow_pickle=False) as a:
                if stress:
                    z["repeat"] = a["repeat"]
                for key in ["i","c"]:
                    np.testing.assert_array_equal(z[key],a[key])
                np.testing.assert_array_equal(z["old"],a["y"])
                z.update({k:a[k] for k in ["W","Wplus","StageA"]})
                if stress:
                    z["old_MLP"] = a["MLP"]
                    z["smooth"] = z["S"]
                    with np.load(HIST/"inputs"/name/"shared.npz", allow_pickle=False) as b:
                        bases = b["bases"]
                        for j,k in enumerate(EXPERTS):
                            z[k] = bases[:, j]
                    with np.load(ROOT/"inputs"/f"stress_controls{f}.npz",allow_pickle=False) as b:
                        np.testing.assert_array_equal(b["i"], ix)
                        np.testing.assert_array_equal(b["c"], c)
                        z.update({k:b[k] for k in ["B","Loose"]})
                else:
                    z.update({k:a[k] for k in EXPERTS+["Loose"]})
                    z["B"] = ref["B"][c,ix]
                    z["B_G"] = bg[ix]
            for model in models:
                y = z[model]
                assert y.shape == (len(ix),625) and np.isfinite(y).all() and y.min() >= -1e-6
                if not stress:
                    top = retrieval(ref, f, ix, y)
                for j,i in enumerate(ix):
                    if not stress and c[j] and model == "B_G":
                        continue
                    t = truths[i]
                    (tp, fp, err), pairs, extra = t.evaluate(y[j], True)
                    r = observations.pop((f,j,model))
                    assert int(r["i"]) == i and ref["fold"][i] == f and ref["species"][i] == r["species"]
                    assert ref["ids"][i] == r["specimen_id" if stress else "specimen"]
                    assert (tp,fp) == (int(r["tp"]),int(r["fp"])), (f,j,model,r)
                    raw = identities[f,j]
                    assert set(raw) == {int(RAMAN[p]) for _, _, peaks in t.sections for p in peaks}
                    assert dict(pairs) == {nu:int(float(v[model])) for nu,v in raw.items()
                                           if v[model] not in ("NA","","0","0.0")}, (f,j,model)
                    if stress:
                        assert len(raw) == int(r["fn"]) + tp == int(r["reference_peaks"])
                        assert r["unit"] == STRESS[c[j]] and int(r["repeat"]) == z["repeat"][j]
                        assert (tp+fp==0) == bool(int(r["zero_rate"]))
                        assert ";".join(map(str,extra)) == r["unmatched_prediction_cm"]
                    else:
                        assert len(raw) == int(r["truth"]) and r["condition"] == CORE[c[j]]
                        assert (tp+fp==0) == bool(int(r["zero"]))
                        if ref["gallery_query"][i]:
                            assert float(r["top1"]) == int(top[j])
                        else:
                            assert not r["top1"] or r["top1"] == "nan"
                        assert "|".join(map(str,extra)) == r["unmatched"]
                        assert "|".join(str(p) for _,p in pairs) == r["matched"]
                    worst = max(worst,abs(math.sqrt(err)-float(r["rmse"])))
                    n += 1
                    hits += tp
            print(name,n,"rows checked",flush=True)
        assert not observations and worst < 1e-10
        print("PASS",tag+"views",n,"rows",hits,"matches. Maximum RMSE error",worst,flush=True)


if __name__ == "__main__":
    main()
