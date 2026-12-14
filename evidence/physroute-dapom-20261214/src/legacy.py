"""One-time staging and standalone count-level replay of the original paper evidence.

Only --stage needs the sibling frozen run. replay() reads only local CSV files,
with no access to fitting code, spectra, labels outside the counts or network.
"""
from pathlib import Path
from argparse import ArgumentParser
import json
import shutil
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "physroute-former-20261213"
T = ROOT / "tables"
L = T / "legacy"
MAIN = ("Table1_clean", "Table2_robustness", "Table3_mechanisms",
        "Table4_transfer", "SI_transfer305")
METRICS = ["macro_f1", "actual_fp", "rmse", "recall"]
DEG = ["mask10", "mask25", "snr20", "snr10"]


def stage():
    """Leave prior outputs and any newly extended main tables untouched."""
    def put(src, dst):
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".partial")
            shutil.copyfile(src, tmp)
            tmp.replace(dst)

    for src in sorted((SOURCE / "tables").glob("*.csv")):
        put(src, L / src.name)
        if src.stem in MAIN:
            put(src, T / src.name)
    for src in sorted((SOURCE / "figures").rglob("*")):
        if src.is_file() and src.suffix in {".svg", ".png", ".csv"}:
            put(src, ROOT / src.relative_to(SOURCE))
    for name in ["FINAL_PAPER_NUMBERS", "MODEL_SELECTION", "MECHANISM_REPORT", "EXECUTION_SUMMARY"]:
        put(SOURCE / "reports" / (name+".md"), ROOT / "reports" / "legacy" / (name+".md"))
    for pat in ("lock*.json", "cal*.json", "retrospective_access.json", "seal4.json"):
        for src in sorted((SOURCE / "configs").glob(pat)):
            put(src, ROOT / "configs" / "legacy" / src.name)
    assert all((L / (name+".csv")).is_file() for name in MAIN)
    assert all((ROOT / "figures" / f"Fig{i}.{ext}").is_file()
               for i in range(1, 5) for ext in ("png", "svg"))
    print("Original PhysRoute tables, source records, figures and version records staged.")


def _read(name):
    return pd.read_csv(L / (name+".csv"), low_memory=False, float_precision="round_trip")


def _compare(frame, expected, keys):
    """Compare keyed rows, never align evidence by file order."""
    left = frame.set_index(keys, verify_integrity=True).sort_index()
    right = expected.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(left.index, right.index, exact=False, check_names=False)
    for col in left:
        np.testing.assert_allclose(left[col], right[col], atol=2e-12, rtol=2e-12,
                                   equal_nan=True, err_msg=col)
    return len(left)


def _species(data, keys):
    groups = data.groupby(keys, sort=True)
    grouped = groups[["tp", "fp", "fn"]].sum()
    den = grouped.tp*2 + grouped.fp + grouped.fn
    grouped["macro_f1"] = (2*grouped.tp / den).fillna(1)
    grouped["actual_fp"] = grouped.fp / groups.size()
    grouped["recall"] = grouped.tp / (grouped.tp + grouped.fn)
    grouped["rmse"] = groups.rmse.mean()
    grouped["zero_rate"] = groups.zero.mean()
    if "top1" in data:
        grouped["top1"] = groups.top1.mean()
    return grouped.reset_index()


def _internal():
    m = _read("internal_samples")
    keys = ["point", "model", "condition"]
    assert not m.duplicated(keys+["sample_id"]).any()
    assert (m.zero == (m.tp + m.fp == 0)).all()
    assert m.groupby("species").fold.nunique().eq(1).all()
    assert m.groupby("fold").species.nunique().eq(22).all()
    assert m.groupby(["fold", "half"]).species.nunique().eq(11).all()
    sp = _species(m, keys + ["fold", "species"])
    g = m.groupby(keys)
    agg = sp.groupby(keys)
    x = agg[METRICS + ["top1", "zero_rate"]].mean()
    x[["tp", "fp", "fn"]] = g[["tp", "fp", "fn"]].sum()
    x["n_truth"] = x.tp + x.fn
    x["n_specimens"], x["n_species"] = g.size(), agg.size()
    x["n_top1"], x["n_top1_species"] = g.top1.count(), agg.top1.count()
    x["zero_specimens"], x["pooled_zero_rate"] = g.zero.sum(), g.zero.mean()
    x["edits"] = g.edited.sum()
    dims = ["n_specimens", "n_species", "n_truth", "n_top1", "n_top1_species"]
    assert (x[dims].values == [160, 88, 794, 72, 38]).all()
    x = x.reset_index()
    t1 = _compare(x[x.condition=="clean"], _read(MAIN[0]), keys)
    levels = [x]
    for tag, conditions in [("mask_mean", DEG[:2]), ("noise_mean", DEG[2:]), ("degraded_mean", DEG)]:
        u = x[x.condition.isin(conditions)].groupby(keys[:2])
        levels.append(u.mean(numeric_only=True).loc[u.size()==len(conditions)].reset_index().assign(condition=tag))
    t2 = _compare(pd.concat(levels), _read(MAIN[1]), keys)
    return m, sp, dict(Table1_clean=t1, Table2_robustness=t2)


def _paired(m, sp, t3):
    # The historical bootstrap sorts species within each fold, then draws
    # complete four-condition species contrasts with replacement in each fold.
    key = ["point", "model", "fold", "species"]
    deg = sp[sp.condition.isin(DEG)].groupby(key).macro_f1.mean().unstack("model")
    count = m[m.condition.isin(DEG)].groupby(["point", "model"])[["tp", "fp"]].sum()
    paired = t3[(t3.panel=="paired") & (t3.condition=="degraded_mean") &
                (t3.metric=="macro_f1") & (t3.population=="internal")]
    rows = []
    for r in paired.itertuples():
        x = deg.loc[r.point]
        d = x.PhysRoute - x[r.reference]
        assert len(d)==88 and d.notna().all()
        rng = np.random.default_rng(2026)
        boot = np.zeros(10000)
        fold = {}
        for k, v in d.groupby(level="fold"):
            boot += rng.choice(v.values,(len(boot),len(v))).sum(1)
            fold[f"fold{k}"] = v.mean()
        lo, hi = np.quantile(boot/len(d), [.025, .975])
        # Wins/ties use the same CSV-reading precision as the original
        # analysis for exact equality. The intervals are rebuilt from counts.
        rows.append(dict(point=r.point, reference=r.reference, delta=d.mean(), lo=lo,
                         hi=hi, n=len(d), positive=(d>0).sum(), tie=(d==0).sum(),
                         negative=(d<0).sum(), **fold))
    n = _compare(pd.DataFrame(rows), paired, ["point", "reference"])
    counts = count.loc["fp130"]
    selected = {}
    for r in rows:
        if r["point"]!="fp130" or r["reference"] not in ["Rule","R1","R2","D","MatchedMLP"]:
            continue
        net = counts.loc["PhysRoute"] - counts.loc[r["reference"]]
        selected[r["reference"]] = dict(**{k:float(v) for k,v in r.items() if k not in ("point","reference")},
                                        net_tp=int(net.tp),net_fp=int(net.fp))
    return n,selected


def _mechanism(t3):
    cross = _read("mechanism_cross_replay")
    labels = ["point","condition","model"]
    z = cross[cross.common]
    sp = _species(z, labels+["species"])
    s = sp.groupby(labels)[METRICS+["zero_rate"]].mean()
    s[["tp","fp","fn"]] = z.groupby(labels)[["tp","fp","fn"]].sum()
    s["n_specimens"] = z.groupby(labels).size()
    s["n_species"] = sp.groupby(labels).size()
    s["low"],s["high"] = z.groupby(labels).low.mean(),z.groupby(labels).high.mean()
    n = _compare(s.reset_index(), t3[(t3.panel=="cross") & (t3.subset=="common")], labels)
    inter = s.xs("X11",level=2)-s.xs("X10",level=2)-s.xs("X01",level=2)+s.xs("X00",level=2)
    wide = inter[METRICS+["zero_rate"]].rename_axis(columns="metric").stack().rename("delta").reset_index()
    m = t3[(t3.panel=="intervention") & (t3.subset=="common") &
           (t3.effect=="interaction") & (t3.metric!="tp")]
    n += _compare(wide, m, ["point","condition","metric"])
    ids = _read("truth_reachability")
    key = ["point","condition","bank"]
    assert not ids.duplicated(key+["sample_id","segment","idx"]).any()
    u = ids.groupby(key)[["reachable","actual","rescued"]].sum()
    u["n"] = ids.groupby(key).size()
    assert u.n.eq(794).all()
    for reason in ["ranking","threshold","unreachable"]:
        u[reason] = (ids.reason==reason).groupby([ids[k] for k in key]).sum()
    assert (u.actual+u.unreachable+u.ranking+u.threshold==u.n).all()
    n += _compare(u.reset_index(), t3[t3.panel=="reach"], key)
    # Folded reach is a union of truth identities, not the maximum count.
    menu = _read("menu_samples")
    keys = key+["mode"]
    sp = _species(menu,keys+["species"])
    q = sp.groupby(keys)[METRICS].mean().rename(columns={"macro_f1":"f1","actual_fp":"fp"})
    q["tp"],q["n"],q["zero"] = menu.groupby(keys).tp.sum(),menu.groupby(keys).size(),menu.groupby(keys).zero.mean()
    n += _compare(q.reset_index(), t3[t3.panel=="menu"], keys)
    c = _read("candidate_ledger")
    best = c[c.legal].groupby(["point","condition","sample_id"]).tp.max().groupby(level=[0,1]).sum()
    np.testing.assert_array_equal(best.to_numpy(), q.xs(("new3","oracle_TP"),level=("bank","mode")).tp)
    routes = _read("route_decisions")
    assert (routes.net_tp==routes.gained-routes.lost).all()
    fields = ["point","condition","reference"]
    g = routes.groupby(fields)
    r = g[["gained","lost","net_tp","net_fp","changed"]].sum()
    r["switches"], r["n"] = g.switch.sum(),g.size()
    n += _compare(r.reset_index(), t3[t3.panel=="route"], fields)
    native = _read("native_queries").groupby("arm").ms
    cost = pd.DataFrame(dict(p50_ms=native.quantile(.5), p95_ms=native.quantile(.95), n=native.size()))
    n += _compare(cost.reset_index(), t3[t3.panel=="cost"], ["arm"])
    k=("fp130","mask25")
    m=u.loc[k+("new3",)]
    return n, dict(mask25_f1_interaction=float(inter.loc[k,"macro_f1"]),
                   mask25_fp_interaction=float(inter.loc[k,"actual_fp"]),
                   mask25_reachable=int(m.reachable), mask25_max_one=int(best.loc[k]),
                   mask25_actual=int(m.actual), historical_neural_p50_ms=float(cost.loc["neural","p50_ms"]))


def _transfer():
    obs = _read("external_observations")
    assert set(obs.loc[obs.repaired,"sample_id"])=={"R250003","R250132"}
    assert (obs.zero==(obs.tp+obs.fp==0)).all()
    assert not obs.duplicated(["point","model","sample_id","wave"]).any()
    risk = _read("risk_inputs")
    risk = risk[risk.population=="external"]
    out = {}
    for cohort,table in ((303,MAIN[3]),(305,MAIN[4])):
        old = _read(table)
        data = obs[~obs.repaired] if cohort==303 else obs
        # Species x wave counts first. Only then average available wavelengths.
        keys = ["point","model"]
        sw = _species(data, keys+["wave","species"])
        union = sw.groupby(keys+["species"])[METRICS].mean().reset_index().assign(wave=0)
        subsets = pd.concat([sw, union]).groupby(keys+["wave"])
        tagged = pd.concat([data,data.assign(wave=0)]).groupby(keys+["wave"])
        t = subsets[METRICS].mean()
        t["n_species"], t["n_specimens"], t["n_obs"] = subsets.size(),tagged.sample_id.nunique(),tagged.size()
        t["tp"], t["zero_rate"] = tagged.tp.sum(), tagged.zero.mean()
        union_rows = t.xs(0, level="wave")
        assert (union_rows[["n_species","n_specimens","n_obs"]].values==[cohort,cohort+89,cohort+431]).all()
        n = _compare(t.reset_index().rename(columns={"wave":"wavelength"}),
                     old[old.panel=="performance"],keys+["wavelength"])
        # Check the actual transferred risk rule, not a new quantile on these cases.
        linked = data[data.model=="PhysRoute"].merge(risk,on=["sample_id","point"],validate="m:1")
        assert len(linked)==2*(cohort+431)
        h = linked[linked.distance<=linked.distance_cut]
        per = _species(h,["point","species","wave"]).groupby(["point","species"])[METRICS].mean()
        r = per.groupby(level="point").mean()
        r["n_specimens"] = h.groupby("point").sample_id.nunique()
        r["n_obs"] = h.groupby("point").size()
        r["n_species"] = h.groupby("point").species.nunique()
        r["coverage"] = r.n_specimens/(cohort+89)
        n += _compare(r.reset_index(),old[(old.panel=="risk") & (old.ranking=="distance") &
                                         (old.section=="threshold")],["point"])
        out[str(cohort)] = dict(rows_checked=n,
                               macro_f1=float(t.loc[("fp130","PhysRoute",0),"macro_f1"]),
                               rule_f1=float(t.loc[("fp130","Rule",0),"macro_f1"]),
                               distance_retained=int(r.loc["fp130","n_specimens"]),
                               retained_species=int(r.loc["fp130","n_species"]),
                               retained_observations=int(r.loc["fp130","n_obs"]),
                               retained_macro_f1=float(r.loc["fp130","macro_f1"]))
    return out


def replay():
    m,sp,checked = _internal()
    t3 = _read(MAIN[2])
    pairs, contrasts = _paired(m,sp,t3)
    mechanisms, evidence = _mechanism(t3)
    checked["Table3_mechanisms_key_rows"] = mechanisms + pairs
    ext = _transfer()
    p = sp[(sp.point=="fp130") & (sp.model=="PhysRoute")]
    return dict(version="Original PhysRoute-Former, Seed 2026; historical retrospective external",
                source="tables/legacy; count-level replay, no new spectra or fitting",
                rows_checked=checked, fp130_clean=float(p[p.condition=="clean"].macro_f1.mean()),
                fp130_degraded=float(p[p.condition.isin(DEG)].macro_f1.mean()),
                contrasts=contrasts, evidence=evidence, external=ext)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true", help="Copy only missing originals from the old run.")
    if parser.parse_args().stage:
        stage()
    else:
        print(json.dumps(replay(),indent=2,allow_nan=False))
