"""Standalone audit of the main results. Python standard library only."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import csv
import json
import math

ROOT = Path(__file__).resolve().parent
T = ROOT / "tables"
POINTS = ("fp130", "fp100")
DEG = ("mask10", "mask25", "snr20", "snr10")
METHODS = ("D", "R1", "R2", "Rule", "MatchedMLP", "PhysRoute", "Rule*",
           "G7-simple", "H7-simple", "MatchedSimple", "MLP", "Graph")
METRICS = ("macro_f1", "rmse", "actual_fp", "recall")


def rows(name):
    with (T / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def group(data, *fields):
    out = defaultdict(list)
    for r in data:
        out[tuple(r[k] for k in fields)].append(r)
    return out


def counts(data):
    return tuple(sum(int(float(r[k])) for r in data) for k in ("tp", "fp", "fn"))


def metrics(data):
    t, p, n = counts(data)
    den = 2*t+p+n
    return (2*t/den if den else 1., fmean(float(r["rmse"]) for r in data),
            p/len(data), t/(t+n) if t+n else None)


def macro(records):
    # A wave with no reference peaks has no recall denominator.
    columns = [[v for v in col if v is not None] for col in zip(*records)]
    return tuple(fmean(col) if col else None for col in columns)


def check(row, values):
    for k, value in values.items():
        assert math.isclose(float(row[k]), value, rel_tol=1e-12, abs_tol=1e-12), (k, row[k], value)


def internal():
    data = [r for name in ("legacy/internal_samples", "official_samples")
            for r in rows(name) if r["model"] in METHODS]
    assert len(data) == 160 * 5 * len(POINTS) * len(METHODS)
    assert all(len({r["fold"] for r in records}) == 1
               for records in group(data, "species").values())
    groups = group(data, "point", "model", "condition")
    tables = {(r["point"], r["model"], r["condition"]): r for r in rows("Table2_robustness")
              if r["panel"] == "performance"}
    clean = {(r["point"], r["model"]): r for r in rows("Table1_clean")}
    by_species, result = {}, {}
    for point in POINTS:
        result[point] = {}
        for model in METHODS:
            deg = defaultdict(list)
            totals = [0, 0, 0]
            for condition in ("clean", *DEG):
                block = groups[point, model, condition]
                assert len(block) == len({r["sample_id"] for r in block}) == 160
                c = counts(block)
                assert c[0] + c[2] == 794
                pooled = {key: metrics(v) for key, v in group(block, "fold", "species").items()}
                assert len(pooled) == 88
                values = dict(zip(METRICS, macro(pooled.values())))
                check(tables[point, model, condition], values)
                if condition == "clean":
                    check(clean[point, model], values)
                    normal = values["macro_f1"]
                else:
                    for key, v in pooled.items():
                        deg[key].append(v)
                    totals = [x+y for x, y in zip(totals, c)]
            assert all(len(v) == 4 for v in deg.values())
            averages = {k: macro(v) for k, v in deg.items()}
            stats = dict(zip(METRICS, macro(averages.values())))
            check(tables[point, model, "degraded_mean"], stats)
            by_species[point, model] = {k: v[0] for k, v in averages.items()}
            result[point][model] = dict(clean_f1=normal, degraded=stats, tp=totals[0], fp=totals[1])
    for row in rows("official_paired"):
        if (row["subset"], row["metric"], row["condition"]) != ("policy", "macro_f1", "degraded_mean"):
            continue
        point, ref = row["point"], row["reference"]
        if ref in METHODS:
            y, x = by_species[point, "Graph"], by_species[point, ref]
            g, b = result[point]["Graph"], result[point][ref]
            check(row, dict(n=88, delta=fmean(y[k]-x[k] for k in x),
                            net_tp=g["tp"]-b["tp"], net_fp=g["fp"]-b["fp"]))
    for row in rows("legacy/paired"):
        if (row["population"], row["condition"], row["metric"], row["reference"]) == (
                "internal", "degraded_mean", "macro_f1", "Rule"):
            y, x = (by_species[row["point"], m] for m in ("PhysRoute", "Rule"))
            check(row, dict(n=88, delta=fmean(y[k]-x[k] for k in x)))
    return result


def actions():
    result = {}
    active = [r for r in rows("official_samples") if r["model"] == "Rule*" and r["graph_enabled"] == "True"]
    for point in POINTS:
        block = [r for r in active if r["point"] == point]
        assert len(block) == 400 and {r["fold"] for r in block} == {"1", "2"}
        records = [r for r in rows("fourstep_actions") if r["point"] == point and r["condition"] != "clean"]
        assert len(records) == 640
        keys = ("raw_opportunity", "opportunity", "preferred_relative", "rejected_relative",
                "released_relative", "released_scalar")
        stats = {k: sum(int(r[k]) for r in records) for k in keys}
        stats["changes_vs_rule_star_in_400_enabled_views"] = sum(r["changed_spectrum"] == "True" for r in block)
        result[point] = stats
    route = [r for r in rows("legacy/route_decisions") if r["point"] == "fp130"
             and r["reference"] == "Rule" and r["condition"] in DEG]
    assert len(route) == 640
    result["original_vs_rule_fp130"] = dict(changed=sum(r["changed"] == "True" for r in route),
        **{k: sum(int(float(r[k])) for r in route) for k in ("gained", "lost", "net_tp", "net_fp")})
    return result


def transfer():
    obs = [r for r in rows("legacy/external_observations") if r["model"] in ("PhysRoute", "Rule", "R1")]
    result = {}
    for size, filename in [(303, "Table4_transfer"), (305, "SI_transfer305")]:
        table = {(r["point"], r["model"], int(float(r["wavelength"]))): r
                 for r in rows(filename) if r["panel"] == "performance"}
        data = [r for r in obs if size == 305 or r["repaired"] == "False"]
        blocks = group(data, "point", "model")
        assert len(blocks) == 6
        for (point, model), block in blocks.items():
            assert len(block) == len(group(block, "sample_id", "wave")) == size+431
            for wave in (0, 532, 780, 785):
                selected = [r for r in block if not wave or int(r["wave"]) == wave]
                per_species = defaultdict(list)
                for (s, w), part in group(selected, "species", "wave").items():
                    per_species[s].append(metrics(part))
                values = macro([macro(v) for v in per_species.values()])
                n = dict(n_species=len(per_species), n_specimens=len(group(selected, "sample_id")),
                         n_obs=len(selected))
                check(table[point, model, wave], dict(**n, **dict(zip(METRICS, values))))
                if model == "PhysRoute" and point == "fp130" and wave == 0:
                    result[str(size)] = dict(**n, **dict(zip(METRICS, values)))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    print(json.dumps(dict(internal=internal(), actions=actions(), retrospective=transfer(),
                          checks="passed"), indent=2, allow_nan=False))
