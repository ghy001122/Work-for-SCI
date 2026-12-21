"""Offline, read-only verification of released ID+ scoring records, controls and decisions."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inventory():
    entries = rows("manifest.csv")
    require(len({r["path"] for r in entries}) == len(entries), "duplicate manifest entries")
    for item in entries:
        path = (ROOT / item["path"]).resolve()
        require(path.is_relative_to(ROOT), "path outside snapshot")
        data = path.read_bytes()
        require(sha(data) == item["sha256"] and len(data) == int(item["bytes"]), item["path"])
    print("SHA-256 verified for", len(entries), "files")


def unpack(tmp, baseline):
    for record in rows("ledger_sources.csv"):
        rel = Path(record["public_file"])
        require(rel.parent.as_posix() in ("scores","baseline") and rel.name.endswith(".csv.gz"), "ledger path")
        data = gzip.decompress((ROOT / rel).read_bytes())
        require(sha(data) == record["uncompressed_sha256"], rel)
        dest = (tmp / rel).with_suffix("")
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(data)
        if baseline and rel.parent.name == "baseline":
            require(sha((baseline / dest.name).read_bytes()) == record["source_sha256"],
                    "Not the archived Delta ledger: " + dest.name)


def scientific_checks(tmp, baseline):
    import pandas as pd
    import reproduce
    import check_goal
    import study
    from identity_audit import audit
    read = lambda p: pd.read_csv(p, encoding="utf-8-sig", float_precision="round_trip")
    score = tmp / "scores"
    results = reproduce.recompute(score, model="IDPlus", baseline=baseline or tmp / "baseline")
    primary = check_goal.read_values(ROOT / "scores/primary.json")
    published = check_goal.read_values(ROOT / "replay/independent.json")
    check_goal.check_values(primary, results)
    check_goal.check_values(published, results)
    require(set(results) == set(published) and len(results) == 55, "unexpected metrics")
    print("55 replayed values. Largest absolute deviation from primary:",
          max(abs(results[k]-primary[k]) for k in results))
    decisions, report = check_goal.evaluate(results)
    official = json.loads((ROOT / "replay/tier_report.json").read_text(encoding="utf-8"))
    require(all(official[k] == v for k,v in report.items()), "tier mismatch")
    spec = check_goal.contract()
    expected = {}
    for item in decisions:
        expected["primary", item["metric"], float(item["target"])] = item["op"]
        if item["stretch"] is not None:
            expected["stretch", item["metric"], float(item["stretch"])] = item["op"]
    for key in spec["tier1_extra_strict_positive"]:
        expected["extra", key, 0.] = ">"
    for key, target in spec["added_challenges"].values():
        expected["challenge", key, target] = ">="
    gates = rows("replay/all_gates.csv")
    require(len(gates) == len(expected) == 65, "gate count")
    for item in gates:
        name = item["metric"]
        target = float(item["target"])
        op = expected.pop((item["family"], name, target))
        hit = check_goal.OPS[op](results[name], target)
        require(op == item["op"] and int(hit) == int(item["met"]) and
                item["status"] == ("MET" if hit else "MISS"), name)
        for value, field in [(primary[name], "value"), (results[name], "replay")]:
            require(math.isclose(value, float(item[field]), rel_tol=0, abs_tol=1e-10), name)
    require(not expected, "unmatched gate")
    print("65 verdicts verified. Scientific result:", report["primary_met"], "/ 46 primary,",
          sum(t == "MET" for t in report["tier1_extra"].values()), "/ 7 extra,",
          report["stretch_met"], "/ 8 stretch,", report["added_met"], "/ 4 challenges.")
    print("Tier 1:", report["tier1_numeric"], "Tier 2:", report["tier2_numeric"])
    trials = read(ROOT / "scores/inner_trials.csv")
    require(len(trials) == 20 and trials.groupby("outer")["round"].nunique().tolist() == [5]*4,
            "incomplete training-side summary")
    locks = [study.choose(block.to_dict("records")) for _,block in trials.groupby("outer")]
    saved = json.loads((ROOT / "replay/training.json").read_text(encoding="utf-8"))
    winners = [r["recipe"] for r in locks]
    require(winners == saved["selected"] and all(r["chosen"] == 1 for r in locks)
            and study.vote(locks) == saved["deployment"], "selection differs")
    recipes = json.loads((ROOT / "src/recipes.json").read_text(encoding="utf-8"))
    for i, recipe in enumerate(winners + [study.vote(locks)]):
        filename = f"q{i}.json" if i < 4 else "deployment.json"
        record = json.loads((ROOT / "locks" / filename).read_text(encoding="utf-8"))
        require(record["recipe"] == recipe and record["config"] == recipes[recipe]
                and record["seeds"] == [2026, 2027, 2028]
                and record["commit"] == spec["fixed_commit"], filename)
        require(len(set(record["training_species"])) == (66 if i < 4 else 88), filename)
        if i == 4:
            require(record["votes"] == winners, "unexpected deployment votes")
    print("Selection from stored inner metrics:", winners, "deployment:", study.vote(locks))
    core = read(score / "core_views.csv")
    identities = audit(core, read(score / "g3_reference_views.csv"))
    for key in ["counts", "paired", "frequency", "condition_overlap"]:
        pd.testing.assert_frame_equal(identities[key], read(ROOT / ("tables/identity_" + key + ".csv")),
                                      check_dtype=False, check_exact=False, rtol=0, atol=1e-10)
    counts = identities["counts"]
    print(counts.loc[(counts.scope == "all") & counts.method.isin(["S","Delta","IDPlus"])].to_string(index=False))
    main = core[(core.method == "IDPlus") & (core.condition != "clean")].set_index(["specimen_id","condition"])
    parent = core[(core.method == "S") & (core.condition != "clean")].set_index(["specimen_id","condition"])
    action = {0:"Keep", 1:"T", 2:"SUP", 3:"ADD", 4:"ADD", 5:"ADD"}
    details = (main[["tp","fp"]] - parent[["tp","fp"]]).assign(action=main.action.map(action))
    actual = details.groupby("action").agg(issued=("tp","size"),tp=("tp","sum"),fp=("fp","sum"))
    require(len(main) == actual.issued.sum() == 640 and actual.loc["Keep", ["tp","fp"]].eq(0).all(),
            "degraded decisions incomplete")
    for row in rows("tables/TS17.csv"):
        if row["Input"] == "Four degradations":
            expected = [int(row[k].replace("−","-")) for k in ["Issued","Net TP","Net FP"]]
            require(actual.loc[row["Action"]].tolist() == expected, "action mismatch")
    print(actual.to_string())
    print("PASS: archived counts and decisions agree. This does not certify scientific success.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="optional original Delta scores directory at abdaf14")
    parser.add_argument("--hash-only", action="store_true", help="standard library only")
    args = parser.parse_args()
    inventory()
    if args.hash_only:
        return
    sys.path.insert(0, str(ROOT / "src"))
    with TemporaryDirectory(prefix="idplus-") as d:
        tmp = Path(d)
        unpack(tmp, args.baseline)
        scientific_checks(tmp, args.baseline)


if __name__ == "__main__":
    main()
