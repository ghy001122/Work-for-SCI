"""Check published aggregates, without specimen records or third-party libraries."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
import csv
import hashlib
import json
import math
import operator

ROOT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def rows(table):
    return read_csv(ROOT / "tables" / (table + ".csv"))


def one(table, **selector):
    matches = [r for r in rows(table) if all(r[k] == str(v) for k, v in selector.items())]
    if len(matches) != 1:
        raise ValueError((table, selector, len(matches)))
    return matches[0]


def eq(a, b):
    if not math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=0):
        raise ValueError((a, b))


def check_files():
    records = read_csv(ROOT / "manifest.csv")
    for r in records:
        data = (ROOT / r["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != r["sha256"] or len(data) != int(r["bytes"]):
            raise ValueError("Changed file " + r["file"])
    eq(sum(r["file"].endswith(".csv") for r in records), 20)


def check():
    check_files()
    info = json.loads((ROOT / "study.json").read_text(encoding="utf-8"))
    systems = {r["method"]: r for r in rows("systems")}
    eq(len(systems), 32)
    d = systems["DHO"]
    def value(k, m="DHO"):
        return float(systems[m][k])
    def diff(k, m):
        return value(k) - value(k, m)

    for m, r in systems.items():
        eq(r["deg_f1"], fmean(value(k, m) for k in ("mask10", "mask25", "snr20", "snr10")))
        eq(r["deg_tp"], int(r["U"]) + int(r["R"]))
        eq(r["deg_n_ref"], 4 * 794)
        budget = value("clean_mfp", m) <= 1.171 and value("deg_mfp", m) <= .96 and value("deg_fp", m) <= 550
        if str(budget) != r["budget"]:
            raise ValueError("Budget " + m)
    for r in rows("contrasts"):
        eq(r["delta"], diff(r["metric"], r["base"]))
        eq(r["delta"], float(r["value"]) - float(r["reference"]))
    for r in rows("identities"):
        eq(r["U_delta"], int(r["new"]) - int(r["lost"]))
        eq(r["U_delta"], diff("U", r["base"]))
        eq(r["R_delta"], diff("R", r["base"]))
    for r in rows("conditions"):
        eq(r["f1"], value("clean_f1" if r["condition"] == "clean" else r["condition"], r["method"]))
    folds = rows("folds")
    eq(len(folds), 4)
    for r in folds:
        eq(r["DHO_minus_L"], float(r["DHO_minus_Lplus"]) + float(r["Lplus_minus_L"]))
    eq(fmean(float(r["DHO_minus_L"]) for r in folds), diff("deg_f1", "L"))
    eq(sum(int(r["changes_all_views"]) for r in folds), one("decisions", panel="core", arm="DHO")["edits"])
    edits = [r for r in rows("actions") if r["panel"] == "degraded"]
    eq(sum(int(r["views"]) for r in edits), 640)
    for k in ("tp", "fp"):
        eq(sum(int(r[k + "_delta"]) for r in edits), diff("deg_" + k, "Lplus"))
    for r in rows("actions"):
        eq(r["tp_delta"], int(r["gains"]) - int(r["losses"]))
    opp = one("opportunities", subset="degraded")
    eq(opp["edited"], sum(int(r["views"]) for r in edits if r["action"] != "KEEP"))
    eq(opp["net_tp"], int(opp["dt_pos"]) - int(opp["dt_neg"]))
    cats = defaultdict(list)
    for r in rows("stress"):
        if r["model"] == "DHO":
            cats[r["category"]].append(float(r["f1"]))
    eq(len(cats), 4)
    eq(fmean(map(fmean, cats.values())), d["stress_f1"])
    noise = rows("noise")
    eq(sum(int(r["views"]) for r in noise), 7200)
    for r in noise:
        eq(r["delta"], float(r["value"]) - float(r["reference"]))
    deploy = info["deployment"]
    if deploy["maximum_edit_score"] >= deploy["tau"] or deploy["edits"] != 0:
        raise ValueError("Deployment mismatch")
    for r in rows("external_contrasts"):
        a = one("external", cohort=r["cohort"], model=r["arm"])
        b = one("external", cohort=r["cohort"], model=r["base"])
        for source, delta in [("f1", "delta"), ("tp", "net_tp"), ("fp", "fp_delta")]:
            eq(r[delta], float(a[source]) - float(b[source]))
    for r in rows("wavelengths"):
        eq(r["micro"], int(r["both"]) / int(r["shared"]))
    for r in rows("swaps"):
        eq(r["delta"], float(r["own"]) - float(r["swapped"]))
    for r in rows("swap_differences"):
        eq(r["delta"], float(r["value"]) - float(r["reference"]))

    # Reconstruct the observed side of each rule. Interval endpoints are inputs.
    obs = {}
    for name, field in [("deg_f1_min", "deg_f1"), ("tp_min", "deg_tp"), ("U_min", "U"),
                        ("mask25_min", "mask25"), ("snr10_min", "snr10"), ("fp_max", "deg_fp"),
                        ("deg_mfp_max", "deg_mfp"), ("clean_f1_min", "clean_f1"),
                        ("top1_min", "top1"), ("clean_mfp_max", "clean_mfp"),
                        ("stress_f1_min", "stress_f1"), ("stress_fp_lt", "stress_fp"),
                        ("empty_max", "stress_empty")]:
        obs[name] = value(field)
    for k in ("deg_f1_min", "U_min", "clean_f1_min", "top1_min", "stress_f1_min"):
        obs["stretch_" + k] = obs[k]
    for k in ("clean_mfp", "deg_mfp", "deg_fp"):
        obs["old_" + k] = value(k)
    obs["diff_L_min"] = diff("deg_f1", "L")
    obs["clean_rmse_diff_L_lt"] = diff("clean_rmse", "L")
    obs["lower95_L_gt"] = one("contrasts", base="L", metric="deg_f1")["lo"]
    obs["lower95_gt"] = one("contrasts", base="linear", metric="deg_f1")["lo"]
    for m in ["S", "W", "R2", "L"]:
        obs["better_than_" + m] = diff("stress_f1", m)
    obs["SNR15"] = one("stress", model="DHO", unit="SNR15")["f1"]
    for r in noise:
        obs["sigma{sigma}_{snr}dB".format(**r)] = r["delta"]
    for n in ("303", "305"):
        cohort = one("external", cohort=n, model="DHO")
        obs["F1_" + n] = cohort["f1"]
        for m in ("S", "L"):
            alt = one("external", cohort=n, model=m)
            for k in ("tp", "f1"):
                obs[f"{n}_{k}_minus_{m}"] = float(cohort[k]) - float(alt[k])
    for m in ("S", "L"):
        for k in ("recall", "gap"):
            obs[f"equal_calls_{k}_minus_{m}"] = one("swap_differences", metric=k, base=m)["delta"]
    gap = one("swaps", method="DHO", control="equal_calls")["delta"]
    obs["stretch_equal_count_gap_min"] = obs["stretch_equal_count_gap_high_min"] = gap
    for k in ("deg_mfp", "deg_fp"):
        obs[k + "_minus_linear"] = diff(k, "linear")
    for m in ("mlp", "no_graph", "no_set", "Gaussian", "Lplus", "no_soft", "no_uot", "fixed_gamma", "no_nuc"):
        obs["deg_f1_minus_" + m] = diff("deg_f1", m)
    for m in ("B", "B_G", "Delta", "IDPlus", "S", "V5", "W", "R2", "Lfit", "Lgap"):
        obs["system_minus_" + m] = diff("deg_f1", m)
    tests = rows("goals")
    eq(len(tests), 76)
    ops = {">":operator.gt, "<":operator.lt, ">=":operator.ge, "<=":operator.le}
    counts = Counter()
    for rule in tests:
        x = float(obs.pop(rule["criterion"]))
        eq(x, rule["observed"])
        status = "MET" if ops[rule["operator"]](x, float(rule["threshold"])) else "NOT_MET"
        if status != rule["status"]:
            raise ValueError(rule["criterion"])
        counts[rule["group"], rule["tier"], status] += 1
    eq(len(obs), 0)
    for r in rows("groups"):
        for k in ("MET", "NOT_MET", "UNTESTED"):
            eq(r[k], counts[r["group"], r["tier"], k])
        if r["tier"] == "primary":
            expected = "MET" if int(r["NOT_MET"]) == 0 else "NOT_MET"
            if info["scientific_groups"][r["group"]] != (expected == "MET"):
                raise ValueError(r["group"])
            print(r["group"], expected, r["MET"], "/", int(r["MET"]) + int(r["NOT_MET"]))
    print("DHO %.6f   L %.6f   difference %+.6f" % (value("deg_f1"), value("deg_f1","L"), diff("deg_f1","L")))
    print("SUMMARY CHECKS PASSED | 20 aggregate tables | 76 criteria | independent new species UNTESTED")


if __name__ == "__main__":
    check()
