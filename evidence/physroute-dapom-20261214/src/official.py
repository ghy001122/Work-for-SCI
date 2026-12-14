"""S3: score sealed policies once; summaries and decision replay need only CSVs.

Run after fourstep.py. The new predictions are never passed to model selection.
Legacy table rows are keyed to the original frozen release, not to refit data.
"""
from pathlib import Path
from functools import lru_cache
import json
import sys
import os
import numpy as np
import pandas as pd
import legacy

R = Path(__file__).resolve().parents[1]
T, K, S = R/"tables", R/"configs", R/"sealed"
OLD = R.parent/"rpa-former-20261212"
POINTS = ("fp130","fp100")
COND = ("clean","mask10","mask25","snr20","snr10")
DEG = COND[1:]
POLICY = ("Graph","MLP","Rule*","G7-simple","H7-simple","MatchedSimple")
PERM = tuple(f"{stream}{k}" for stream in ("Query","Vote") for k in range(3))
PREFIX = dict(zip(POLICY[:5], ["Graph","MLP","Rule","G7","H7"]))
SCORES = [*legacy.METRICS,"zero_rate","top1"]
COUNTS = ["tp","fp","fn"]
KEYS = ["point","model","condition"]


def save(name, df):
    path = T/f"{name}.csv"
    tmp = path.with_suffix(f".partial{os.getpid()}")
    df.to_csv(tmp,index=False,encoding="utf-8")
    tmp.replace(path)
    return df


def read(name):
    return pd.read_csv(T/f"{name}.csv",low_memory=False,float_precision="round_trip")


def dump(path,obj):
    def scalar(x):
        if isinstance(x,np.generic):
            return x.item()
        raise TypeError(type(x))
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=scalar),encoding="utf-8")
    tmp.replace(path)


def _load_seals():
    receipt = json.loads((K/"SEALS.json").read_text(encoding="utf-8-sig"))
    assert receipt, "No final seal"
    out = {}
    fields = ["i","c","fold","half","effective_menu","graph_enabled","mlp_enabled","D_y"]
    for name in [*PREFIX.values(),*PERM]:
        fields += [name+"_y",name+"_slot"]
    fields += [name+"_permuted" for name in PERM]
    for point in POINTS:
        batches = []
        for f in range(4):
            with np.load(S/f"f{f}_p{point[2:]}.npz",allow_pickle=False) as a:
                n = len(a["i"])
                z = {}
                for key in fields:
                    v = a[key]
                    z[key] = v if v.ndim else np.repeat(v,n)
            assert (z["fold"]==f).all()
            batches.append(z)
        out[point] = {k:np.concatenate([b[k] for b in batches]) for k in fields}
    return out


def _published(z):
    """Sort by the specimen key. Do not rely on a coincidence of file order."""
    i,c = z["i"],z["c"]
    order = np.lexsort((i,c))
    assert np.array_equal(i[order],np.tile(np.arange(160),5))
    assert np.array_equal(c[order],np.repeat(np.arange(5),160))
    k = ["i","c","fold","half","effective_menu","graph_enabled","mlp_enabled","D_y"]
    p = {name:z[name][order] for name in k}
    menus = p["effective_menu"]
    use = p["graph_enabled"].astype(bool)
    assert set(menus)<=set(("H7","G7","A3")) and np.array_equal(use, menus!="A3")
    for model in (*POLICY[:5],*PERM):
        prefix = PREFIX.get(model,model)
        for field in ("_y","_slot"):
            p[model+field] = z[prefix+field][order]
        if model in PERM:
            p[model+"_permuted"] = z[prefix+"_permuted"][order].astype(bool)
    # In disabled folds both replacement policies release frozen PhysRoute.
    assert np.array_equal(p["Graph_y"][~use],p["MLP_y"][~use])
    for field in ("_y","_slot"):
        v = p["Graph"+field].copy()
        for menu in ("G7","H7"):
            v[menus==menu] = p[menu+"-simple"+field][menus==menu]
        p["MatchedSimple"+field] = v
    for model in (*POLICY,*PERM):
        y = p[model+"_y"]
        assert y.shape==(800,625) and np.isfinite(y).all() and y.min()>=-1e-7,model
    return p


def score(seals):
    """Only this function imports the real scorer and accesses historical targets."""
    assert (K/"SEALS.json").is_file() and set(seals)==set(POINTS)
    valid = {pt:_published(z) for pt,z in seals.items()}
    sys.path.append(str(OLD/"src"))
    from base import corpus, truth
    from score_internal import add_top
    d = corpus()
    rows, identities = [], []
    for pt,z in valid.items():
        i,c = z["i"],z["c"]
        assert np.array_equal(z["fold"],d["fold"][i]) and np.array_equal(z["half"],d["half"][i])
        frame = pd.DataFrame(dict(point=pt, condition=np.asarray(COND)[c],sample_id=d["ids"][i],
                                    species=d["species"][i],fold=d["fold"][i],half=d["half"][i],
                                    effective_menu=z["effective_menu"],graph_enabled=z["graph_enabled"],
                                    mlp_enabled=z["mlp_enabled"]))
        assert frame.groupby("fold").effective_menu.nunique().eq(1).all()
        # A view is scored once per distinct prediction; no redetection per
        # group, fold, threshold decision, permutation summary or bootstrap.
        seen = [dict() for _ in i]
        for method in (*POLICY,*PERM):
            pred = z[method+"_y"]
            metrics = []
            for j,(idx,spectrum) in enumerate(zip(i,pred)):
                key = spectrum.tobytes()
                if key not in seen[j]:
                    tr = truth(int(idx))
                    vec,hits,miss = tr.evaluate(spectrum,details=True)
                    n = sum(len(ix) for _,_,ix in tr.sections)
                    seen[j][key] = ([int(vec[0]),int(vec[1]),int(n-vec[0]),float(np.sqrt(vec[2]))],hits,miss)
                counts,hits,miss = seen[j][key]
                metrics.append(counts)
                if method in POLICY:
                    ids = (pt,method,d["ids"][idx],COND[c[j]],int(d["fold"][idx]),d["species"][idx])
                    linked = dict(hits)
                    for seg,(_,_,positions) in enumerate(truth(int(idx)).sections):
                        for peak in positions:
                            nu = 180+2*int(peak)
                            identities.append((*ids,seg,nu,linked.get(nu),("tp" if nu in linked else "fn")))
                    identities.extend((*ids,None,None,int(nu),"fp") for nu in miss)
            sm = frame.copy()
            sm["model"] = method
            sm[COUNTS+["rmse"]] = np.asarray(metrics)
            sm["zero"] = sm.tp+sm.fp==0
            sm["edited"] = np.any(pred!=z["D_y"],axis=1)
            sm["slot"] = z[method+"_slot"]
            sm["changed_slot"] = z[method+"_slot"] != z["Graph_slot"]
            sm["changed_spectrum"] = (pred!=z["Graph_y"]).any(1)
            sm["permuted"] = z[method+"_permuted"] if method in PERM else False
            gallery = []
            for block in pred.reshape(5,160,625):
                result = pd.DataFrame(index=np.arange(160))
                add_top(result,block,d)
                gallery.extend(result.top1.to_numpy())
            sm["top1"] = gallery
            rows.append(sm)
    hit_columns = ["point","model","sample_id","condition","fold","species","segment",
                   "truth_cm","pred_cm","status"]
    save("official_peak_identity",pd.DataFrame(identities,columns=hit_columns))
    return save("official_samples",pd.concat(rows,ignore_index=True))


def summaries(sm, folds=False):
    keys = KEYS + (["fold"] if folds else [])
    assert not sm.duplicated(KEYS+["sample_id"]).any()
    assert (sm.zero==(sm.tp+sm.fp==0)).all()
    sp = legacy._species(sm, KEYS+["fold","species"])
    group, agg = sm.groupby(keys), sp.groupby(keys)
    scores = agg[SCORES].mean()
    scores[COUNTS] = group[COUNTS].sum()
    scores["n_truth"] = scores.tp+scores.fn
    scores["n_specimens"],scores["n_species"] = group.size(),agg.size()
    scores["n_top1"],scores["n_top1_species"] = group.top1.count(),agg.top1.count()
    scores["zero_specimens"],scores["pooled_zero_rate"] = group.zero.sum(),group.zero.mean()
    scores["edits"] = group.edited.sum()
    if not folds:
        assert (scores[["n_specimens","n_species","n_truth","n_top1","n_top1_species"]].values==
                [160,88,794,72,38]).all()
    scores = scores.reset_index()
    others = [scores]
    for name,conditions in [("mask_mean", DEG[:2]), ("noise_mean", DEG[2:]), ("degraded_mean", DEG)]:
        sel = scores[scores.condition.isin(conditions)]
        g = sel.groupby([key for key in keys if key!="condition"])
        others.append(g.mean(numeric_only=True).loc[g.size()==len(conditions)].reset_index().assign(condition=name))
    return sp,pd.concat(others,ignore_index=True)


@lru_cache(maxsize=32)
def _draws(sizes):
    rng = np.random.default_rng(2026)
    out = []
    for n in sizes:
        sample = rng.integers(n,size=(10000,n))
        offset = n*np.arange(len(sample))[:,None]
        out.append(np.bincount((sample+offset).ravel(),minlength=10000*n).reshape(10000,n))
    return np.concatenate(out,1).astype(float)


def _contrast(frame, label, reference, subset, active, records):
    """Combine conditions inside species. Preserve integer sums for TP/FP/FN."""
    idx = ["fold","species","condition"]
    one = frame[frame.model=="Graph"].set_index(idx).sort_index()
    ref = frame[frame.model==reference].set_index(idx).sort_index()
    assert one.index.equals(ref.index)
    d = one[SCORES+COUNTS]-ref[SCORES+COUNTS]
    data = []
    for condition in (*COND,"degraded_mean","without_mask10"):
        conditions = DEG if condition=="degraded_mean" else DEG[1:] if condition=="without_mask10" else [condition]
        v = d[d.index.get_level_values("condition").isin(conditions)]
        groups = v.groupby(level=["fold","species"])
        assert groups.size().eq(len(conditions)).all()
        q = groups[SCORES].mean()
        q[COUNTS] = groups[COUNTS].sum()
        data.append((condition,q,-1))
        if condition=="degraded_mean" and q.index.get_level_values(0).nunique()>1:
            dropped = int(q.macro_f1.groupby(level="fold").mean().idxmax())
            data.append(("without_best_fold",q.drop(index=dropped,level="fold"),dropped))
    for condition,q,dropped in data:
        base = dict(point=label,reference=reference,model="Graph",subset=subset,
                    condition=condition,excluded_fold=dropped)
        active.append(q.reset_index().assign(**base))
        for columns in [SCORES[:-1],["top1"]]:
            block = q[columns].dropna()
            if len(block)==0:
                continue
            sizes = tuple(block.groupby(level="fold").size().tolist())
            boot = np.einsum("ij,jk->ik",_draws(sizes),block.to_numpy())/len(block)
            lo,hi = np.quantile(boot,[.025,.975],axis=0)
            for j,col in enumerate(columns):
                vals = block[col]
                rows = {f"fold{f}":delta for f,delta in vals.groupby(level="fold").mean().items()}
                records.append(dict(**base,metric=col,n=len(vals),delta=vals.mean(),lo=lo[j],hi=hi[j],
                                    positive=(vals>0).sum(),tie=(vals==0).sum(),negative=(vals<0).sum(),
                                    net_tp=int(q.tp.sum()),net_fp=int(q.fp.sum()),net_fn=int(q.fn.sum()),**rows))


def paired(sp, sm):
    active, records = [], []
    refs = ("PhysRoute","D","R1","R2","Rule","MatchedMLP","Fixed","old_F",
            "B","Rule*","MatchedSimple","G7-simple","H7-simple","MLP")
    for point,frame in sp.groupby("point"):
        for ref in refs:
            _contrast(frame,point,ref,"policy",active,records)
        shared = sm[(sm.point==point) & sm.graph_enabled & sm.mlp_enabled].fold.unique()
        if len(shared):
            _contrast(frame[frame.fold.isin(shared)],point,"MLP","joint_enabled",active,records)
    return pd.concat(active,ignore_index=True), pd.DataFrame(records)


def _permutation(sm, sp):
    rows = []
    for (pt,fold),x in sm[sm.model.isin(PERM)].groupby(["point","fold"]):
        assert x.graph_enabled.nunique()==1
        if not x.graph_enabled.iloc[0]:
            continue
        ix = ["species","condition"]
        sub = sp[(sp.point==pt) & (sp.fold==fold)]
        base = sub[sub.model=="Graph"].set_index(ix).sort_index()
        for method,b in x.groupby("model"):
            ctrl = sub[sub.model==method].set_index(ix).sort_index()
            assert ctrl.index.equals(base.index)
            delta = ctrl.macro_f1-base.macro_f1
            for cond in [*COND,"degraded_mean","all_five"]:
                co = DEG if cond=="degraded_mean" else COND if cond=="all_five" else [cond]
                a = b[b.condition.isin(co)]
                v = delta[delta.index.get_level_values("condition").isin(co)]
                rows.append(dict(point=pt,fold=fold,condition=cond,stream=method[:-1],replicate=int(method[-1]),
                              views=len(a),permuted=a.permuted.sum(),species=a.species.nunique(),
                              action_changes=a.changed_slot.sum(),spectrum_changes=a.changed_spectrum.sum(),
                              coverage=a.permuted.mean(),action_change_rate=a.changed_slot.mean(),
                              spectrum_change_rate=a.changed_spectrum.mean(),delta_f1=v.mean()))
    a = pd.DataFrame(rows)
    if a.empty:
        return a
    g = a.groupby(["point","condition","stream","replicate"])
    keys = ["views","permuted","species","action_changes","spectrum_changes"]
    merged = g[keys].sum()
    merged["delta_f1"] = g.delta_f1.mean()
    merged["coverage"] = merged.permuted/merged.views
    merged["action_change_rate"] = merged.action_changes/merged.views
    merged["spectrum_change_rate"] = merged.spectrum_changes/merged.views
    return pd.concat([a,merged.reset_index().assign(fold=-1)],ignore_index=True)


def _s_gate(evidence, passed, b):
    checks = {}
    for name in ("chosen-expert-zero","scale-shadow"):
        row = evidence[name]
        usable = [(row.get("delta_"+metric),row.get("n_"+metric,0)) for metric in ("sam","logprom")]
        valid = [v for v,n in usable if n and v is not None and np.isfinite(v)]
        checks[name] = dict(positive_tp=row["net_tp"]>0, fp_not_higher=row["net_fp"]<=0,
                            multiple_species=row["positive_species"]>=2, multiple_folds=row["positive_folds"]>=2,
                            multiple_specimens=row["positive_specimens"]>=2,shape_not_worse=any(v<=0 for v in valid))
    relative = evidence["relative_views"]>0
    positive = passed and relative and all(all(v.values()) for v in checks.values())
    limited = b and relative and all(evidence[k]["net_fp"]<0 and
                any(evidence[k].get("n_"+x,0) and evidence[k].get("delta_"+x) is not None
                    and evidence[k]["delta_"+x]<0 for x in ("sam","logprom")) for k in checks)
    return dict(qualified=positive,limited_suppression=limited and not positive,checks=checks,
                definition="Actual relative releases in degraded views; fixed .10 point. "
                           "Require non-increasing FP for a positive TP claim, no post-hoc FP tolerance. "
                           "At least one paired shape error non-increasing; missing denominators never pass.")


def judge(sm, tables, folds, s_evidence):
    """Use fp130 unrounded measurements only; fp100 is a supporting analysis."""
    t = tables[tables.point=="fp130"]
    clean = t[t.condition=="clean"].set_index("model")
    degraded = t[t.condition=="degraded_mean"].set_index("model")
    clean_graph, clean_d = clean.loc["Graph"], clean.loc["D"]
    g,d,r1,old,rule,simple = [degraded.loc[x] for x in ("Graph","D","R1","PhysRoute","Rule*","MatchedSimple")]
    silent = folds[(folds.point=="fp130") & folds.condition.isin(DEG)].pivot(
        index=["fold","condition"],columns="model",values="zero_rate")
    # Record both the original-method and rule/D silence checks; a new whole
    # silent fold-condition must not be concealed by the four-condition mean.
    new = (silent.Graph==1) & (silent[["D","Rule*","PhysRoute"]]<1).any(axis=1)
    checks = dict(clean_f1=clean_graph.macro_f1-clean_d.macro_f1>=-.003,
                  clean_rmse=clean_graph.rmse-clean_d.rmse<=.001,
                  clean_top1=clean_graph.top1-clean_d.top1>=-.015,
                  clean_fp=clean_graph.actual_fp<=1.30,
                  no_new_silent_cell=not new.any(),degraded_silence=g.zero_rate-old.zero_rate<=.05,
                  degraded_fp=g.actual_fp-d.actual_fp<=.10)
    a = dict(protected=all(checks.values()),vs_original=g.macro_f1-old.macro_f1>=.005,
             vs_R1=g.macro_f1-r1.macro_f1>=.005,vs_RuleStar=g.macro_f1-rule.macro_f1>=.003,
             vs_simple=g.macro_f1-simple.macro_f1>=.003,fp=g.actual_fp-r1.actual_fp<=.05,
             recall=g.recall>=old.recall,net_tp=g.tp>old.tp)
    b = dict(protected=all(checks.values()),vs_original=g.macro_f1-old.macro_f1>=-.003,
             vs_R1=g.macro_f1-r1.macro_f1>=-.003,vs_RuleStar=g.macro_f1-rule.macro_f1>=-.003,
             fp=old.actual_fp-g.actual_fp>=.05,recall=g.recall-old.recall>=-.003)
    A, B = all(a.values()), all(b.values())
    s = _s_gate(s_evidence["fp130"],A or B,B)
    methods = sm[(sm.model=="Graph") & (sm.point=="fp130")]
    f = methods.groupby("fold")
    assert f.effective_menu.nunique().eq(1).all()
    menus = f.effective_menu.first().to_dict()
    votes = [sum(x==m for x in menus.values()) for m in ("H7","G7")]
    deploy = (A or B) and max(votes)>=3
    return dict(primary="fp130",secondary="fp100",enabled=sorted(map(int,methods[methods.graph_enabled].fold.unique())),
                mlp_enabled=sorted(map(int,methods[methods.mlp_enabled].fold.unique())),
                menus={str(k):v for k,v in menus.items()},protection=checks,
                new_silent_cells=[f"{k}:{c}" for k,c in new[new].index],
                A=A,B=B,S=s["qualified"],checks_A=a,checks_B=b,checks_S=s,
                final_method="Graph" if A or B else "PhysRoute",same_menu_max=max(votes),
                deployment_precondition=deploy,external_version="Original PhysRoute (retrospective)",
                fp130=dict(clean_f1=clean_graph.macro_f1,degraded_f1=g.macro_f1,
                           degraded_recall=g.recall,degraded_fp=g.actual_fp,
                           delta_vs_original=g.macro_f1-old.macro_f1,
                           net_tp_vs_original=int(round(4*(g.tp-old.tp))),
                           net_fp_vs_original=int(round(4*(g.fp-old.fp)))))


def _joint(sm):
    old = legacy._read("internal_samples")
    assert set(old.model).isdisjoint(sm.model)
    keys = ["point","condition","sample_id","species","fold","half"]
    graph = sm[sm.model=="Graph"].set_index(keys).sort_index()
    assert graph.index.is_unique and len(graph)==1600
    orig = old[old.model=="PhysRoute"].set_index(keys).sort_index()
    assert graph.index.equals(orig.index)
    mask = ~graph.graph_enabled
    for col in COUNTS+["rmse","top1"]:
        np.testing.assert_allclose(graph.loc[mask,col],orig.loc[mask,col],atol=1e-12,rtol=0,equal_nan=True)
    return pd.concat([old,sm],ignore_index=True)


def _cost(s):
    native = legacy._read("native_cost").set_index("arm")
    names = {"PhysRoute":"neural","D":"D","Rule":"r","MatchedMLP":"mlp","B":"B"}
    counts = {}
    for file in sorted(K.glob("fit?_logs.json")):
        log = json.loads(file.read_text(encoding="utf-8-sig"))
        for method,arm in [("Graph","att"),("MLP","mlp")]:
            for record in log[arm]:
                params = int(record["params"])
                assert counts.setdefault(method,params)==params
    out = s.copy()
    out["native_p50_ms"] = s.model.map({k:native.loc[v,"p50_ms"] for k,v in names.items()})
    out["native_p95_ms"] = s.model.map({k:native.loc[v,"p95_ms"] for k,v in names.items()})
    out["native_source"] = np.where(out.native_p50_ms.notna(),"Original V100, 40 x batch 1","NA")
    neural = {k:int(native.loc[v,"neural"]) for k,v in names.items()}
    total = {k:int(native.loc[v,"parameters"]) for k,v in names.items()}
    for method,params in counts.items():
        neural[method] = params
        total[method] = int(native.loc["neural","backbone"] + native.loc["neural","physical_heads"] + params)
    out["active_router_parameters"] = s.model.map(neural)
    out["active_system_parameters"] = s.model.map(total)
    return out


def _tables(scores, pairs, folds):
    primary = scores[~scores.model.isin(PERM)].copy()
    primary["version"] = np.where(primary.model.isin(POLICY),"DAPOM evaluation","Original archive")
    save("Table1_clean",_cost(primary[primary.condition=="clean"]))
    primary["panel"] = "performance"
    primary["count_convention"] = np.where(primary.condition.str.endswith("_mean"),
                                              "mean per condition","pooled")
    pair = pairs[(pairs.metric=="macro_f1") & pairs.condition.isin([*COND,"degraded_mean"])].copy()
    pair["version"] = "DAPOM evaluation"
    pair["panel"],pair["count_convention"] = "paired_graph_minus_reference","net pooled"
    subt = folds[folds.model.isin([*POLICY,"D","R1","R2","PhysRoute"])].copy()
    subt["version"] = np.where(subt.model.isin(POLICY),"DAPOM evaluation","Original archive")
    subt["panel"] = "fold"
    subt["count_convention"] = np.where(subt.condition.str.endswith("_mean"),"mean per condition","pooled")
    save("Table2_robustness",pd.concat([primary,pair,subt],ignore_index=True))
    pieces = [legacy._read("Table3_mechanisms").assign(version="Original archive")]
    for name,panel in (("inner_menu_gate","menu_gate"),("SI_inner_methods","inner_methods"),
                       ("SI_inner_expressivity","inner_expressivity"),("fourstep_summary","fourstep"),
                       ("fourstep_pairs","decomposition"),("fourstep_opportunity","opportunity"),
                       ("SI_formal_expressivity","formal_expressivity"),("SI_action_domain","domain"),
                       ("official_permutation","permutation")):
        if (T/f"{name}.csv").is_file():
            a = read(name)
            if "role" in a and panel.startswith("inner"):
                a = a[a.role=="val"]
            pieces.append(a.assign(panel=panel,version="DAPOM evaluation"))
    save("Table3_mechanisms",pd.concat(pieces,ignore_index=True))
    for name in legacy.MAIN[3:]:
        save(name,legacy._read(name).assign(version="Original PhysRoute; retrospective"))


def _evidence():
    return json.loads((K/"s_evidence.json").read_text(encoding="utf-8-sig"))


def replay():
    """Offline reproduction of the new policy from counts and four-step evidence."""
    sm = read("official_samples")
    assert set(sm.model)==set(POLICY+PERM)
    counts = _joint(sm)
    sp,scores = summaries(counts)
    _,folds = summaries(counts,True)
    perf = read("Table2_robustness")
    check = legacy._compare(scores[~scores.model.isin(PERM)],perf[perf.panel=="performance"],KEYS)
    legacy._compare(scores[scores.condition.eq("clean") & ~scores.model.isin(PERM)],read("Table1_clean"),KEYS)
    species,pairs = paired(sp,sm)
    pkeys = ["point","model","subset","condition","reference","metric"]
    n = legacy._compare(pairs,read("official_paired"),pkeys)
    final = judge(sm,scores,folds,_evidence())
    reference = json.loads((K/"verdict.json").read_text(encoding="utf-8-sig"))
    numeric = final.pop("fp130")
    saved = reference.pop("fp130")
    for k,v in numeric.items():
        np.testing.assert_allclose(v,saved[k],rtol=0,atol=1e-12)
    assert final==reference
    return dict(rows_checked=check,paired_rows=n,decision=final["final_method"],
                A=final["A"],B=final["B"],S=final["S"],fp130=numeric)


def run(seals=None):
    if not (K/"SEALS.json").is_file():
        raise RuntimeError("Formal scoring requires the complete release receipt.")
    s = _evidence()
    if (T/"official_samples.csv").is_file():
        sm = read("official_samples")
    else:
        sm = score(seals if seals is not None else _load_seals())
    assert len(sm)==2*800*(len(POLICY)+len(PERM)) and set(sm.model)==set(POLICY+PERM)
    joined = _joint(sm)
    sp,scores = summaries(joined)
    _,folds = summaries(joined,True)
    save("official_species",sp)
    save("official_summary",scores)
    save("official_folds",folds)
    split,contrasts = paired(sp,sm)
    save("official_paired_species",split)
    save("official_paired",contrasts)
    save("official_permutation",_permutation(sm,sp))
    # Cross-check graph measurements against the independently replayed fourth arm.
    fs = read("fourstep_summary")
    target = fs[(fs.method=="released") & (fs.subset=="all") & fs.condition.isin(COND)]
    cols = ["point","condition",*COUNTS,*legacy.METRICS,"zero_rate"]
    prediction = scores[(scores.model=="Graph") & scores.condition.isin(COND)]
    legacy._compare(prediction[cols], target, ["point","condition"])
    verdict = judge(sm,scores,folds,s)
    _tables(scores,contrasts,folds)
    dump(K/"verdict.json",verdict)
    return verdict


if __name__=="__main__":
    if "--replay" in sys.argv:
        print(json.dumps(replay(),default=lambda x:x.item(),indent=2))
    else:
        run()
        print((K/"verdict.json").read_text(encoding="utf-8"))
