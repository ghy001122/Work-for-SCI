"""Read numerical values directly from table cells. Exit 0=all numbers met, 1=miss, 2=incomplete.
This check cannot certify a training split, manuscript, or the scientific origin of a table.
"""
import argparse
import csv
import json
import math
import operator
from pathlib import Path

OPS={">=":operator.ge,"<=":operator.le,">":operator.gt,"<":operator.lt}
HERE=Path(__file__).resolve().parent

def read_value(root,loc,cache):
    # Each locator points at a unique CSV row and one column. Use plain string equality on keys.
    if not isinstance(loc,dict) or not loc.get("source") or not loc.get("row") or not loc.get("column"):
        raise ValueError("missing table cell locator")
    path=(root/loc["source"]).resolve()
    if root not in path.parents or path.suffix.lower()!=".csv" or path.name=="goal_report.csv":
        raise ValueError("source must be a result CSV under the run root")
    if path not in cache:
        with path.open("r",encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            if len(set(reader.fieldnames or []))!=len(reader.fieldnames or []):
                raise ValueError("ambiguous CSV header")
            cache[path]=list(reader)
    row=loc["row"]
    if isinstance(row,str):
        row={"metric":row}
    if not isinstance(row,dict) or not row:
        raise ValueError("specify nonempty row key columns")
    found=[r for r in cache[path] if all(k in r and r[k]==str(v) for k,v in row.items())]
    if len(found)!=1:
        raise ValueError("need exactly one matching row, got "+str(len(found)))
    value=float(found[0][loc["column"]])
    if not math.isfinite(value):
        raise ValueError("nonfinite value")
    return value

def evaluate(root, criteria=HERE/"criteria.json"):
    root=Path(root).resolve()
    rules=json.loads(Path(criteria).read_text(encoding="utf8"))["rules"]
    mapping=root/"scores"/"metrics.json"
    places=json.loads(mapping.read_text(encoding="utf-8-sig")) if mapping.exists() else {}
    cache,report={},[]
    for rule in rules:
        key=rule["key"]
        loc=places.get(key,{})
        result=dict(group=rule["group"],metric=key,description=rule["description"],op=rule["op"],
                    target=rule["target"],stretch=rule.get("stretch",""),value="",margin="",
                    main_status="MISSING",stretch_status="",locator=json.dumps(loc,ensure_ascii=False),note="")
        try:
            v=read_value(root,loc,cache)
            k=rule["kind"]
            if (k in ("count","integer") and not v.is_integer()) or (k in ("count","nonnegative") and v<0):
                raise ValueError("invalid count or sign")
            if (k=="rate" and not 0<=v<=1) or (k=="delta" and abs(v)>1):
                raise ValueError("rate/difference must be in fraction units")
            if (key=="hard537" and v>537) or (key=="ext303_edits" and v>392) or (key=="ext305_edits" and v>394):
                raise ValueError("count exceeds cohort")
            fn=OPS[rule["op"]]
            result["value"]=v
            result["margin"]=(v-rule["target"])*(1 if rule["op"][0]==">" else -1)
            result["main_status"]="MET" if fn(v,rule["target"]) else "MISS"
            if "stretch" in rule:
                result["stretch_status"]="MET" if fn(v,rule["stretch"]) else "MISS"
        except (OSError,KeyError,TypeError,ValueError,csv.Error) as exc:
            result["note"]=str(exc)
        report.append(result)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("work/spectroflow_omega"))
    dest=p.parse_args().run.resolve()
    if not (dest/"scores").is_dir():
        p.error("Run start.py first or pass --run")
    rows=evaluate(dest)
    out=dest/"scores"/"goal_report.csv"
    with out.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for group in sorted({r["group"] for r in rows}):
        items=[r for r in rows if r["group"]==group]
        print(group,*(f"{flag}={sum(r['main_status']==flag for r in items)}" for flag in ("MET","MISS","MISSING")))
    print(out,"\nNumeric screen only. Check protocol, scope, UQ, figures and paper against the manual.")
    return 2 if any(r["main_status"]=="MISSING" for r in rows) else int(any(r["main_status"]=="MISS" for r in rows))

if __name__=="__main__":
    raise SystemExit(main())

