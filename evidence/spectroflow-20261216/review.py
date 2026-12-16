"""Check integrity and reconstruct goal-level estimates with the standard library."""
from collections import defaultdict
import csv
import hashlib
import json
import operator
from pathlib import Path
from statistics import mean
from subprocess import run
import sys

ROOT = Path(__file__).resolve().parent
SF = "SpectroFlow"


def rows(name):
    path = (ROOT if "/" in name else ROOT / "tables") / (name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as h:
        yield from csv.DictReader(h)


def check(a, b):
    assert abs(float(a) - float(b)) < 1e-10, (a, b)


def f1(g):
    tp, fp, n = sum(int(r["tp"]) for r in g), sum(int(r["fp"]) for r in g), sum(
        int(r["truth"]) if "truth" in r else int(r["tp"]) + int(r["fn"]) for r in g)
    return 2 * tp / (tp + fp + n) if tp + fp + n else 1.0


def group(rows, *keys):
    d = defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in keys)].append(r)
    return d


def integrity():
    n = 0
    for r in rows("manifest"):
        p = ROOT / r["path"]
        assert p.stat().st_size == int(r["bytes"]), p
        assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], p
        n += 1
    data = json.loads((ROOT / "FROZEN.json").read_text(encoding="utf-8"))
    for entry in data["releases"]:
        for name in ("stageA", "stageB", "generator", "release", "weights"):
            assert all((ROOT / f).is_file() for f in entry[name].split("|"))
        for name in ("a0.npz", "shared.npz"):
            assert (ROOT / entry["inputs"] / name).is_file()
    seal = json.loads((ROOT / "tables/external_access.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((ROOT / "sealed/external.npz").read_bytes()).hexdigest() == seal["seal"]
    print("Verified files:", n, "| releases:", len(data["releases"]))
    return data


def core(out):
    scores = {}
    for (model,), rr in group(rows("views"), "model").items():
        assert len(rr) == len(set((r["i"], r["condition"]) for r in rr)) == 800
        for c in ("clean", "degraded", "mask10", "mask25", "snr20", "snr10"):
            a = [r for r in rr if (r["condition"] != "clean" if c == "degraded" else r["condition"] == c)]
            g = list(group(a, "species", "condition").values())
            assert len(g) == (352 if c == "degraded" else 88)
            scores[model, c] = dict(f1=mean(map(f1, g)), tp=sum(int(r["tp"]) for r in a),
                fp=sum(int(r["fp"]) for r in a), macro_fp=mean(mean(int(r["fp"]) for r in b) for b in g),
                top1=mean(mean(float(r["top1"]) for r in b if r["top1"]) for b in g if any(r["top1"] for r in b)))
    for r in rows("performance"):
        for k, v in scores[r["model"], r["condition"]].items():
            check(v, r[k])
    for c in ("clean", "degraded", "mask25", "snr10"):
        for k, v in scores[SF, c].items():
            out[c + "_" + k] = v
    a = [r for r in rows("identities") if r["condition"] != "clean"]
    seen = group(a, "i", "nu")
    assert len(seen) == 794 and all(len(v) == 4 for v in seen.values())
    dead = {k: v for k, v in seen.items() if not any(int(r[m]) for r in v for m in ("D", "R1", "R2"))}
    rescued = {k for k, v in dead.items() if any(int(r[SF]) for r in v)}
    assert len(dead) == 537 and rescued == {(r["i"], r["nu"]) for r in rows("recovered")}
    out["released_distinct"] = len(rescued)
    events = [sum((int(r["R"]) > 0, int(r[SF]) > 0) == key for r in a)
              for key in [(True, True), (False, True), (True, False)]]
    assert sum(events[:2]) == scores[SF, "degraded"]["tp"]
    assert events[0] + events[2] == scores["R", "degraded"]["tp"]
    print("Core F1, kept/gained/lost vs R, change in FP, rescued identities:", out["degraded_f1"], events,
          out["degraded_fp"] - scores["R", "degraded"]["fp"], (len(rescued), len(dead)))


def stress(out):
    cells = [["Low05", "Low15", "Low20"], ["Mid10", "High10"], ["SNR15"], ["Mask10+20"]]
    scores = {}
    for (model,), a in group(rows("stress_views"), "model").items():
        if model not in (SF, "W", "Wplus"):
            continue
        z = group(a, "unit")
        assert sum(len(z[u,]) for cat in cells for u in cat) == 1760
        values = {u: mean(map(f1, group(z[u,], "repeat", "species").values())) for cat in cells for u in cat}
        scores[model] = mean(mean(values[u] for u in cat) for cat in cells)
        for r in rows("stress"):
            if r["model"] == model and r["unit"] == "four_category":
                check(scores[model], r["f1"])
    for k in ("W", "Wplus"):
        out["four_category_vs_" + k] = scores[SF] - scores[k]
    print("Stress F1:", scores)


def flow(out):
    data = group(rows("results/g3/fixed_cases"), "arm")
    def hits(arm):
        return {(r["fold"], r["j"], r["slot"], r["parent"]): set(r["hits"].split()) for r in data[arm,]}
    template = hits("template")
    assert len(template) == 208
    for r in rows("results/g3/fixed_summary"):
        arm = r["arm"]
        cand = hits(arm)
        assert cand.keys() == template.keys()
        gross = sum(len(cand[k] - template[k]) for k in template)
        lost = sum(len(template[k] - cand[k]) for k in template)
        for key, v in [("gained", gross), ("lost", lost), ("net", gross - lost)]:
            check(r[key], v)
        out["fixed_gross_" + arm] = gross
        if arm in ("cfm", "ot"):
            print("Fixed proposals vs template:", arm, gross, lost, gross - lost)


def external(out):
    methods = group(rows("external_observations"), "model")
    for n, ref in [(303, "LogPhyMoE"), (305, "R1")]:
        for model in (SF, ref):
            a = [r for r in methods[model,] if n == 305 or r["repaired"] == "False"]
            by_species = group(a, "species")
            assert (len(by_species), len(group(a, "specimen_id")), len(a)) == (n, n+89, n+431)
            score = mean(mean(map(f1, group(v, "wave").values())) for v in by_species.values())
            dest = "cohort_" + str(n) if model == SF else "reference_" + str(n)
            out[dest] = score
            if model == SF:
                out["exceed_" + ref + "_" + str(n)] = score
        print("Retrospective species union:", n, out["cohort_" + str(n)], ref, out["reference_" + str(n)])


def main():
    if not __debug__:
        raise RuntimeError("Use normal Python without -O")
    frozen = integrity()
    out = {}
    for task in (core, stress, flow, external):
        task(out)
    run([sys.executable, "-I", "-B", str(ROOT / "src/verify_voi.py")], check=True)
    for r in rows("voi"):
        if (r["arm"], r["condition"], r["policy"]) == ("complete", "four", "joint"):
            out[r["k_per160"] + "_slots_F1_vs_random"] = float(r["delta_f1"])
            if int(r["k_per160"]) == 40:
                for k in ("delta_macro_fp", "delta_total_fp"):
                    out["25pct_" + k] = float(r[k])
                out["25pct_F1_vs_random"] = float(r["delta_f1"])
    op = {">=": operator.ge, ">": operator.gt, "<=": operator.le}
    flags = defaultdict(list)
    for r in rows("targets"):
        x, limit = out[r["metric"]], float(r["target"])
        check(x, r["result"])
        if r["metric"].startswith("exceed_"):
            check(limit, out["reference_" + r["metric"][-3:]])
        ok = op[r["operator"]](x, limit)
        assert r["status"] == ("PASS" if ok else "FAIL")
        flags[r["goal"] + ("_stretch" if r["level"] == "stretch" else "")].append(ok)
    assert sum(map(len, flags.values())) == 29
    for k, goal in frozen["goals"].items():
        a = flags[k]
        status = "NA" if not a else "PASS" if all(a) else "PARTIAL" if k == "G3" and any(a) else "FAIL"
        assert status == goal, (k, status, goal)
    print("PASS. All 29 target checks:", frozen["goals"])


if __name__ == "__main__":
    main()
