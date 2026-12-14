"""Independent standard-library checks and crosswalk of missed peak occurrences."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
T = ROOT/"tables"
OLD = ROOT.parent/"physroute-dapom-20261214/tables/legacy/truth_reachability.csv"
CONDITIONS = ("mask10","mask25","snr20","snr10")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def pair_key(r, field):
    return (r["sample_id"], r["condition"], int(r[field]))


def miss_sources():
    previous = {}
    for r in rows(OLD):
        if r["point"]=="fp130" and r["bank"]=="new3" and r["condition"] in CONDITIONS:
            key = pair_key(r, "wavenumber")
            assert key not in previous
            previous[key] = r
    assert len(previous)==3176
    counts = {c: Counter() for c in (*CONDITIONS,"all")}
    identities = defaultdict(list)
    for r in rows(T/"peak_changes.csv"):
        if (r["point"],r["budget"],r["model"])!=("fp130","near","PSG") or r["condition"] not in CONDITIONS:
            continue
        key = pair_key(r, "ref")
        prior = previous.pop(key)
        assert all(prior[k]==r[k] for k in ("species","fold","half","segment"))
        assert int(r["ref"])==180+2*int(r["index"])
        union = any(int(r[k]) for k in ("D","R1","R2"))
        keep = bool(int(r["keep"]))
        assert union==(prior["reachable"]=="True") and keep==(prior["actual"]=="True")
        assert r["anchor_pos"]==r["pred_pos"] and r["gained"]==r["lost"]=="0"
        cause = prior["reason"]
        assert cause in ("hit","unreachable","ranking","threshold")
        assert (cause=="hit")==keep and (cause!="unreachable")==union
        miss = r["miss_reason"]
        assert (miss=="")==keep and miss in ("","no_edge","reachable_not_generated")
        edge = miss=="reachable_not_generated"
        identity = (r["sample_id"], r["segment"], r["index"])
        identities[identity].append((union, keep, edge, int(r["history"])))
        for c in (r["condition"], "all"):
            b = counts[c]
            b["reference_events"] += 1
            b["original_union"] += int(union)
            if keep:
                b["original_hits"] += 1
            else:
                b["misses"] += 1
                b[cause] += 1
                b[cause+("_edge" if edge else "_no_edge")] += 1
                b["psg_edge" if edge else "psg_no_edge"] += 1
    assert not previous and len(identities)==794
    for events in identities.values():
        assert len(events)==4
        assert {x[3] for x in events}=={sum(x[0] for x in events)}
    never = [v for v in identities.values() if not any(x[0] for x in v)]
    assert len(never)==537 and sum(any(x[2] for x in v) for v in never)==495
    assert sum(any(x[1] for x in v) for v in identities.values())==152
    fields = ("reference_events original_union original_hits misses unreachable unreachable_edge "
              "unreachable_no_edge ranking ranking_edge ranking_no_edge threshold threshold_edge "
              "threshold_no_edge psg_edge psg_no_edge").split()
    result = []
    for c, b in counts.items():
        assert b["misses"]==b["psg_edge"]+b["psg_no_edge"]==b["reference_events"]-b["original_hits"]
        assert b["misses"]==sum(b[k] for k in ("unreachable","ranking","threshold"))
        result.append({"condition":c,**{k:b[k] for k in fields}})
    return result


def score_views():
    grouped = defaultdict(list)
    for r in rows(T/"samples.csv"):
        grouped[r["point"],r["budget"],r["model"]].append(r)
    table = {(r["point"],r["budget"],r["model"],r["condition"]):r for r in rows(T/"summary.csv")}
    assert len(grouped)==40
    out = {}
    for key, sample in sorted(grouped.items()):
        assert len(sample)==len({(x["sample_id"],x["condition"]) for x in sample})==800
        assert len({x["sample_id"] for x in sample})==160
        assert len({x["species"] for x in sample})==88
        breakdown = {}
        for cond in ("clean",)+CONDITIONS:
            s = [r for r in sample if r["condition"]==cond]
            assert len(s)==160
            per_species = defaultdict(list)
            for r in s:
                per_species[r["species"]].append(r)
            assert len(per_species)==88
            def totals(block):
                return [sum(int(v[k]) for v in block) for k in ("tp","fp","fn")]
            tp,fp,fn = totals(s)
            assert tp+fn==794
            f1, false, rmse, recall = [],[],[],[]
            for block in per_species.values():
                t,p,n = totals(block)
                f1.append(2*t/(2*t+p+n) if 2*t+p+n else 1.)
                false.append(p/len(block))
                rmse.append(mean(float(r["rmse"]) for r in block))
                if t+n:
                    recall.append(t/(t+n))
            breakdown[cond] = dict(macro_f1=mean(f1), actual_fp=mean(false), rmse=mean(rmse),
                                   recall=mean(recall), tp=tp, fp=fp, fn=fn)
        breakdown["degraded_mean"] = {
            k:(sum if k in ("tp","fp","fn") else mean)(breakdown[c][k] for c in CONDITIONS)
            for k in breakdown["clean"]}
        for name, metrics in breakdown.items():
            target = table[(*key,name)]
            for metric, value in metrics.items():
                assert math.isclose(value,float(target[metric]),rel_tol=0,abs_tol=1e-12),(key,name,metric)
        if key[-1] in ("PSG","Det","MLP","Swap0","Swap1","Swap2"):
            assert not any(int(r[k]) for r in sample for k in ("changed","edits","lost","gained","outside"))
        if key[-1]=="PSG":
            out["_".join(key[:2])] = dict(clean_f1=breakdown["clean"]["macro_f1"],**breakdown["degraded_mean"])
    return out


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions to run this verification.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",type=Path,help="Export the crosswalk to a new file instead of checking the published CSV")
    args = parser.parse_args()
    scores = score_views()
    counts = miss_sources()
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(counts[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(counts)
    else:
        assert [{k:str(v) for k,v in r.items()} for r in counts]==list(rows(T/"miss_crosswalk.csv"))
    gates = [r for r in rows(T/"release_counts.csv") if (r["point"],r["budget"],r["method"])==("fp130","near","PSG")]
    assert len(gates)==8
    decision = Counter()
    for r in gates:
        part = "fallback" if r["active"]=="False" else "infinite" if math.isinf(float(r["tau"])) else "finite"
        decision[part]+=int(r["views"])
        assert int(r["passed"])==int(r["accepted"])==0
        if part=="finite":
            assert float(r["max_score"])<float(r["tau"])
    assert decision==dict(fallback=400,infinite=305,finite=95)
    print(json.dumps(dict(verified=True, policies=40, settings=scores, primary_flow=decision,
                          peak_occurrences=counts[-1], distinct_reference_peaks=794,
                          never_reached=537, never_reached_with_at_least_one_edge=495),indent=2))


if __name__ == "__main__":
    main()
