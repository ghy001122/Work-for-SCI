"""V5 独立计量。沿用课题组 V4 评审包 src/reproduce.py 的验证、计分与补测同分期望，L 替代旧 Simple，不再限定 V4 动作编号。"""
from __future__ import annotations
import argparse
import json
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = ("clean", "mask10", "mask25", "snr20", "snr10")
UNITS = {"Low05": ("low", 1), "Low15": ("low", 1), "Low20": ("low", 1),
         "Mid10": ("position", 1), "High10": ("position", 1),
         "SNR15": ("noise", 3), "Mask10+20": ("combined", 3)}
# 旧报告仅六位小数。此二项仅附报，不能替换同轨 W。
ARCHIVE_W = {"clean": .225634, "deg": .170105}
FILES = ("core_views", "stress_views", "g3_reference_views", "g3_shift_views",
         "external_observations", "voi_views")
KEY = ["specimen_id", "condition"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(folder, name, fields):
    p = Path(folder) / (name + ".csv")
    z = pd.read_csv(p, float_precision="round_trip", dtype={"observation_id": str,"reference_cm":str,"matched_reference_cm":str,"matched_prediction_cm":str,"specimen_id":str})
    missing = set(fields) - set(z.columns)
    require(not missing, f"{p.name} 缺字段 {sorted(missing)}")
    return z


def _ints(a, name, upper=None):
    x = pd.to_numeric(a, errors="raise").to_numpy(float)
    require(np.isfinite(x).all() and (x == np.floor(x)).all() and (x >= 0).all(),
            f"{name} 不是非负整数")
    if upper is not None:
        require((x <= upper).all(), f"{name} 越界")
    return x.astype(np.int64)


def _bool(a, name):
    x = a.astype(str).str.lower().map({"true": True, "false": False, "1": True,
                                     "0": False, "1.0": True, "0.0": False})
    require(not x.isna().any(), f"{name} 不是布尔值")
    return x.astype(bool)


def _peaks(v):
    if pd.isna(v):
        return frozenset()
    seq = [float(x) for x in str(v).split("|")]
    require(all(180 <= w <= 1428 and w % 2 == 0 for w in seq) and len(seq) == len(set(seq)),
            "逐峰波数重复或不在主网格")
    return frozenset(map(int, seq))


def _counts(d, ref="n_ref"):
    for column in ("tp", "fp", ref):
        d[column] = _ints(d[column], column)
    require((d.tp <= d[ref]).all(), "TP 超过参考数")


def _equal(a, b, fields, key):
    require(a[key].notna().all().all() and b[key].notna().all().all(), f"键缺失 {key}")
    require(not a.duplicated(key).any() and not b.duplicated(key).any(), f"键重复 {key}")
    x = a.set_index(key).sort_index()
    y = b.set_index(key).sort_index()
    require(x.index.equals(y.index), f"键不匹配 {key}")
    for col in fields:
        require(x[col].notna().all() and np.array_equal(x[col].to_numpy(), y[col].to_numpy()),
                f"{col} 不配对")


def _f1(tp, fp, n):
    den = tp + fp + n
    return np.divide(2.0 * tp, den, out=np.ones(len(den), float), where=den > 0)


def _cells(d, keys):
    # 计数先在物种、单元内相加，空谱和有峰零命中的分母均为所有测件。
    z = d.assign(blank=(d.tp + d.fp == 0), failed=(d.tp == 0) & (d.fp > 0))
    t = z.groupby(keys, sort=True).agg(
        tp=("tp", "sum"), fp=("fp", "sum"), n=("n_ref", "sum"),
        mfp=("fp", "mean"), empty=("blank", "mean"), false_only=("failed", "mean"))
    t["f1"] = _f1(t.tp.to_numpy(), t.fp.to_numpy(), t.n.to_numpy())
    return t


def _core(folder, model, out):
    arms = ["S", "W", "L", "R2", "B", "B_G", "Delta", "IDPlus", "CNN1D", "NoShift", model]
    require(len(set(arms)) == len(arms), "主模型名与对照名重复")
    c = _read(folder, "core_views", KEY + ["method", "fold", "species", "tp", "fp", "n_ref", "top1"])
    c = c[c.method.isin(arms)].copy()
    _counts(c)
    c["fold"] = _ints(c.fold, "fold", 3)
    s = c[c.method.eq("S")]
    lock = s[s.condition.eq("clean")][["specimen_id", "species", "fold", "n_ref"]].copy()
    require(len(lock) == lock.specimen_id.nunique() == 160 and lock.n_ref.sum() == 794,
            "内部标本数或参考数不匹配")
    require(lock.species.nunique() == 88 and (lock.groupby("fold").species.nunique() == 22).all()
            and (lock.groupby("fold").size() == 40).all(), "需固定四折，各折 22 种 40 件")
    require((lock.groupby("species").size() <= 5).all(), "与每种至多五件的冻结设计不符")
    require(lock.groupby("species").fold.nunique().eq(1).all(), "物种跨折")
    if "reference_cm" in c:
        refs = c.reference_cm.map(_peaks)
        require(refs.map(len).eq(c.n_ref).all()
                and refs.groupby(c.specimen_id).nunique().eq(1).all(), "参考坐标在方法或工况间变化")
        if "matched_reference_cm" in c:
            matched = c.matched_reference_cm.map(_peaks)
            require(matched.map(len).eq(c.tp).all() and all(h<=r for h,r in zip(matched,refs)),
                    "命中身份越界或数量与 TP 不符")
    full = lock.merge(pd.DataFrame({"condition": CONDITIONS}), how="cross")
    retrieval = None
    for arm in arms:
        a = c[c.method.eq(arm)]
        _equal(full, a, ["species", "fold", "n_ref"], KEY)
        if arm in ["S", model]:
            q = a[a.condition.eq("clean") & a.top1.notna()]
            _ints(q.top1, "top1", 1)
            require(a.loc[a.condition.ne("clean"),"top1"].isna().all(), "退化视图不可计入检索")
            gallery = a[a.condition.eq("clean") & a.top1.isna()]
            require(len(gallery) == gallery.species.nunique() == 88, "每一物种须恰有一个独立图库标本")
            require(len(q) == 72 and q.species.nunique() == 38 and
                    (q.groupby("fold").size() == 18).all(), "检索查询应为 38 种 72 件")
            if retrieval is not None:
                require(set(q.specimen_id) == retrieval, "主模型和 S 的检索查询不一致")
                out["top1"] = q.groupby("species").top1.mean().mean()
            retrieval = set(q.specimen_id)
    tab = _cells(c, ["method", "condition", "species"])
    per = tab.groupby(["method", "condition"])[["f1", "mfp"]].mean()
    for label, sub in [("clean", CONDITIONS[:1]), ("deg", CONDITIONS[1:])]:
        subtab = per[per.index.get_level_values("condition").isin(sub)].groupby("method").mean()
        f = subtab.loc[model, "f1"]
        out[label + "_f1"] = f
        out[label + "_mfp"] = subtab.loc[model, "mfp"]
        for ref in ("S", "W", "L", "R2", "B", "B_G", "Delta", "IDPlus", "CNN1D"):
            out[label + "_vs_" + ref] = f - subtab.loc[ref, "f1"]
        out[label + "_vs_W_archive"] = f - ARCHIVE_W[label]
    for condition in ("mask25", "snr10"):
        out[condition] = per.loc[(model, condition), "f1"]
    deg = c[~c.condition.eq("clean")].groupby("method")[["tp", "fp"]].sum()
    out["deg_fp"] = deg.loc[model, "fp"]
    out["net_tp"] = deg.loc[model, "tp"] - deg.loc["S", "tp"]
    return c, lock


def _stress(folder, model, lock, out):
    s = _read(folder, "stress_views", ["specimen_id", "species", "fold", "model", "unit",
                                      "category", "repeat", "tp", "fp", "n_ref"])
    arms = [model, "S", "W", "R2", "L"]
    s = s[s.model.isin(arms) & ~s.category.eq("diagnostic")].copy()
    _counts(s)
    s["repeat"] = _ints(s["repeat"], "repeat", 2)
    u = [(name, cat, rep) for name, (cat, n) in UNITS.items() for rep in range(n)]
    expected = lock.merge(pd.DataFrame(u, columns=["unit", "category", "repeat"]), how="cross")
    for arm in arms:
        _equal(expected, s[s.model.eq(arm)], ["fold", "species", "category", "n_ref"],
               ["specimen_id", "unit", "repeat"])
    t = _cells(s, ["model", "category", "unit", "repeat", "species"])
    means = t[["f1", "empty", "false_only"]].groupby(
        ["model", "category", "unit"]).mean().groupby(["model", "category"]).mean().groupby("model").mean()
    out["stress_f1"] = means.loc[model, "f1"]
    out["stress_fp"] = s[s.model.eq(model)].fp.sum()
    out["stress_empty"] = means.loc[model, "empty"]
    out["stress_mislead_vs_R2"] = means.loc[model, "false_only"] - means.loc["R2", "false_only"]
    for ref in arms[1:]:
        out["stress_vs_" + ref] = out["stress_f1"] - means.loc[ref, "f1"]


def _external(folder, model, out):
    e = _read(folder, "external_observations", ["model", "species", "specimen_id", "observation_id",
             "wave", "repaired", "tp", "fp", "n_ref", "changed"])
    e = e[e.model.isin([model, "S"])].copy()
    _counts(e)
    e["changed"] = _bool(e.changed, "changed")
    e["repaired"] = _bool(e.repaired, "repaired")
    x, s = (e[e.model.eq(t)] for t in [model, "S"])
    _equal(x, s, ["species", "specimen_id", "wave", "repaired", "n_ref"], ["observation_id"])
    require(x.observation_id.notna().all() and not x.duplicated(["specimen_id", "wave"]).any(),
            "外部观测不唯一")
    require(not s.changed.any() and (x.groupby("specimen_id").changed.nunique() == 1).all()
            and (x.groupby("specimen_id").species.nunique() == 1).all(), "同件外部改谱或物种标识不一致")
    unchanged = x.loc[~x.changed]
    _equal(unchanged, s[s.observation_id.isin(unchanged.observation_id)], ["tp","fp"], ["observation_id"])
    if "action" in x:
        actions = _ints(x.action, "external action", 5)
        require(np.array_equal(actions!=0,x.changed) and x.groupby("specimen_id").action.nunique().eq(1).all(),
                "外部非恒等编辑与单件动作记录不符")
    require(set(x.loc[x.repaired, "specimen_id"]) == {"R250003", "R250132"}, "修复队列标识有误")
    require(set(x.wave) == {532, 780, 785}, "波长标识有误")
    for n, ns, no in [(303, 392, 734), (305, 394, 736)]:
        a = e if n == 305 else e[~e.repaired]
        z = a[a.model.eq(model)]
        require(len(z) == no and z.species.nunique() == n and z.specimen_id.nunique() == ns,
                f"外部 {n} 队列不完整")
        waves = z.groupby("specimen_id").wave.apply(set)
        require(sum({532, 780} <= g for g in waves) == 238 and
                sum({532, 785} <= g for g in waves) == 104, "跨波长配对数不符")
        cells = _cells(a, ["model", "species", "wave"])
        scores = cells.f1.groupby(["model", "species"]).mean().groupby("model").mean()
        prefix = f"ext{n}_"
        out[prefix + "f1"] = scores[model]
        out[prefix + "vs_S"] = scores[model] - scores["S"]
        out[prefix + "net_tp"] = z.tp.sum() - a.loc[a.model.eq("S"), "tp"].sum()
        out[prefix + "edits"] = z.loc[z.changed, "specimen_id"].nunique()


def _tied_queue(scores, k, groups, tp, fp, n, dtp, dfp):
    """单一工况。截点同分从全队列不放回抽，各物种内枚举恰好入选的子集。"""
    scores, groups, tp, fp, n, dtp, dfp = [
        np.asarray(z) for z in (scores, groups, tp, fp, n, dtp, dfp)]
    require(0 < k <= len(scores) and np.isfinite(scores).all(), "队列分数或名额非法")
    boundary = np.sort(scores)[-k]
    fixed = scores > boundary
    tied = scores == boundary
    nt = int(tied.sum())
    take = k - int(fixed.sum())
    den = comb(nt, take)
    vals = []
    for label in np.unique(groups):
        member = groups == label
        local = np.flatnonzero(tied & member)
        outside = nt - len(local)
        t0 = int(tp[member].sum() + dtp[fixed & member].sum())
        f0 = int(fp[member].sum() + dfp[fixed & member].sum())
        n0 = int(n[member].sum())
        score = 0.
        for selected in product([0, 1], repeat=len(local)):
            need = take - sum(selected)
            if need < 0 or need > outside:
                continue
            t = t0 + sum(dtp[i] for i, yes in zip(local, selected) if yes)
            f = f0 + sum(dfp[i] for i, yes in zip(local, selected) if yes)
            value = 2.0 * t / (n0 + t + f) if n0 + t + f else 1.
            score += (comb(outside, need) / den) * value
        vals.append(score)
    total_fp = fp.sum() + dfp[fixed].sum() + take * dfp[tied].mean()
    return float(np.mean(vals)), float(total_fp)


def _boot_fp_delta(scores, diffs, ix):
    """四队列共享同一次折内抽样；每轮按新件数重算 25% 四舍五入名额。"""
    rng = np.random.default_rng(2026)
    mult = np.concatenate([rng.multinomial(22, np.full(22, 1 / 22), size=10000)
                           for _ in range(4)], axis=1)
    out = np.zeros(len(mult), dtype=float)
    for x, df in zip(scores, diffs):
        order = np.argsort(-x, kind="stable")
        sorted_x = x[order]
        starts = np.flatnonzero(np.r_[True, sorted_x[1:] != sorted_x[:-1]])
        for left in range(0, len(mult), 512):
            sl = slice(left, left + 512)
            reps = mult[sl][:, ix[order]]
            count = reps.sum(1)
            k = (25 * count + 50) // 100
            delta = np.add.reduceat(reps * df[order], starts, axis=1)
            reps = np.add.reduceat(reps, starts, axis=1)
            used = np.minimum(reps, np.maximum(0, k[:, None] - (reps.cumsum(1) - reps)))
            require(np.array_equal(used.sum(1), k), "补测队列重抽名额不一致")
            probability = np.divide(used, reps, out=np.zeros_like(used, float), where=reps > 0)
            out[sl] += (delta * probability).sum(1) - delta.sum(1) * k / count
    return np.quantile(out, [.025, .975])


def _voi(folder, model, core, out):
    v = _read(folder, "voi_views", ["condition", "specimen", "fold", "species", "initial_tp",
              "initial_fp", "ref_count", "restored_tp", "restored_fp", "full_axis_peaks",
              "triage", "distance", "few"]).rename(columns={"specimen": "specimen_id"})
    for k in ("initial_tp", "initial_fp", "restored_tp", "restored_fp", "ref_count", "full_axis_peaks"):
        v[k] = _ints(v[k], k)
    for k in ["triage", "distance", "few"]:
        v[k] = pd.to_numeric(v[k], errors="raise").astype(float)
        require(np.isfinite(v[k]).all(), f"补测分数 {k} 缺失")
    require(np.array_equal(v.few, -v.full_axis_peaks), "少峰对照必须取负的全轴检出数")
    if {"gained", "lost"} <= set(v):
        gained = _ints(v.gained, "gained")
        lost = _ints(v.lost, "lost")
        require(np.array_equal(gained - lost, v.restored_tp - v.initial_tp)
                and (gained <= v.restored_tp).all() and (lost <= v.initial_tp).all(),
                "补测真实增损与净 TP 不符")
    a = core[core.method.eq(model)]
    pre = a[~a.condition.eq("clean")].rename(columns={"tp": "initial_tp", "fp": "initial_fp",
                                                     "n_ref": "ref_count"})
    post = a[a.condition.eq("clean")][["specimen_id", "tp", "fp"]].rename(
        columns={"tp": "restored_tp", "fp": "restored_fp"})
    expected = pre.merge(post, on="specimen_id", validate="m:1")
    _equal(expected, v, ["species", "fold", "initial_tp", "initial_fp", "ref_count",
                         "restored_tp", "restored_fp"], KEY)
    if "matched_reference_cm" in a and {"before_identity", "after_identity"} <= set(v):
        recorded = a.set_index(KEY).matched_reference_cm.map(_peaks).to_dict()
        for row in v.itertuples(index=False):
            before, after = _peaks(row.before_identity), _peaks(row.after_identity)
            require(before == recorded[row.specimen_id, row.condition], "补前身份与主预测不一致")
            require(after == recorded[row.specimen_id, "clean"], "补后身份与主预测不一致")
            if hasattr(row, "gained") and hasattr(row, "lost"):
                require(row.gained == len(after - before) and row.lost == len(before - after),
                        "补测增损含重复或错误身份")
    order = sorted(set(zip(v.fold, v.species)))
    require(len(order) == 88 and all(f == j // 22 for j, (f, _) in enumerate(order)),
            "配对抽样物种映射有误")
    mapping = {sp: j for j, (_, sp) in enumerate(order)}
    panels = [v[v.condition.eq(cond)].sort_values("specimen_id") for cond in CONDITIONS[1:]]
    ix = panels[0].species.map(mapping).to_numpy(int)
    def stack(k):
        return np.stack([p[k].to_numpy() for p in panels])
    t, f, n = (stack(k) for k in ["initial_tp", "initial_fp", "ref_count"])
    dt, df = stack("restored_tp") - t, stack("restored_fp") - f
    scores = {"triage": stack("triage"), "random": np.zeros_like(t, float),
              "risk": stack("distance"), "few": stack("few")}
    for budget in (10, 25, 50):
        results = {}
        for key, x in scores.items():
            vals = [_tied_queue(x[j], 160 * budget // 100, ix, t[j], f[j], n[j], dt[j], df[j])
                    for j in range(4)]
            results[key] = (np.mean([y[0] for y in vals]), sum(y[1] for y in vals))
        for key in ["random", "risk", "few"]:
            out[f"voi{budget}_vs_{key}"] = results["triage"][0] - results[key][0]
        for arm,(mfp,total_fp) in results.items():
            out[f"voi{budget}_{arm}_f1"]=mfp
            out[f"voi{budget}_{arm}_fp"]=total_fp
        if budget == 25:
            out["voi25"] = results["triage"][0]
            out["voi25_fp_delta"] = results["triage"][1] - results["random"][1]
            out["voi25_fp_upper95"] = _boot_fp_delta(scores["triage"], df, ix)[1]


