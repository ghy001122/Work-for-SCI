"""G4 回顾性同标本双波长分析，限冻结预测后的独立评分。仅 NumPy / SciPy。

    out = analyze_pairs(observations, predictions)
    # 对每个键的行表分别导出 CSV。303、305 各调用一次，绝不拼接两队列。

observations 是单队列的记录迭代器。每行有字符串 specimen_id、species、
observation_id（保留前导零）、整数或数字字符串 wave、[625] 相对谱 y 和
二值 mask。predictions 为 {specimen_id: 唯一冻结预测[625]}。网格固定
180:2:1428 cm⁻¹。只读，既不拟合也不按波长修改预测。调用者须核对观测清单、
原始网格、谱的预处理及锁定预测来源。expected=None 仅供测试或清单审计。

pairs 每件每波长对一行，peaks 每个共同实测峰一行。other 表示 780 或 785，
所有差均为 other 减 532。两条实测与同一预测均在共同掩码的各连续段重检。
共同峰指实测间一对一匹配，位移分布受 ±8 窗截断，须并报匹配率及分母。
same_pred 指两个对应实测峰各自匹配到同一预测峰。height 是原相对谱峰顶值，
pred_mae 在所有共同实测峰的各自实测坐标取预测值，包含漏检。rmse 覆盖共同
有效谱点。各项均为描述性诊断，不能代替 G4 单观测原掩码上的正式 F1。

share 仅在至少两个共同峰且高度均为正时计算，各自按共同峰高度和归一化。
敏感性对照将 532 的共同峰高度按 [(10⁷/other-ν)/(10⁷/532-ν)]⁴ 重加权后
再归一化，ν 固定为 532 实测峰位。假定非共振、同模态、相同几何与温度、
光谱响应可比及线宽效应可忽略。只考察 Stokes 频率因子对相对形状的影响。
未知仪器响应、偏振、基线和归一化均可能混杂。不得推断绝对截面、声称验证
完整 Placzek 理论或用此对照修改预测。

species 按波长对分开。峰计数比在种内合并计数，其他连续量先按件再按种
等权。macro 按可估物种等权，区间重抽整物种，保留所有同件配对。差值先
在配对内算。两个波长组可能共享标本，不合并为独立样本。None 写作缺失。
"""
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

AXIS = np.arange(180, 1430, 2)
OTHERS = (780, 785)


def _centres(z):
    """与 d814c5b frozen_geometry.segment_indices 同序，等高取左。"""
    idx = find_peaks(z, prominence=.10)[0]
    blocked = np.zeros(len(z), bool)
    keep = []
    for j in idx[np.argsort(-z[idx], kind="stable")]:
        if not blocked[j]:
            keep.append(int(j))
            blocked[max(0, j-3):j+4] = True
    return np.array(sorted(keep), dtype=int)


def _match(a, b):
    """先最大化配对数，再最小化总绝对距离。输入为同段全局下标。"""
    if not len(a) or not len(b):
        return {}
    d = np.abs(a[:, None] - b[None, :])
    i, j = linear_sum_assignment(np.where(d <= 4, d/4., min(d.shape)+1.))
    return {int(a[u]): int(b[v]) for u, v in zip(i, j) if d[u, v] <= 4}


def _mean(values):
    available = [x for x in values if x is not None]
    return float(np.mean(available)) if available else None


def _axis(j):
    return int(AXIS[j]) if j is not None else None


def _norm_shares(a, b, ix, wave):
    if len(ix) < 2:
        return "fewer_than_two_common_peaks", None
    if min(a.min(), b.min()) <= 0:
        return "nonpositive_height", None
    nu = AXIS[ix]
    weighted = a * ((1e7/wave - nu)/(1e7/532 - nu))**4
    return "ok", (a/a.sum(), b/b.sum(), weighted/weighted.sum())


_PAIR_METRICS = (
    "shift_cm", "abs_shift_cm", "height_diff", "height_mae",
    "pred_mae_532", "pred_mae_other", "pred_mae_delta",
    "share_mae", "share_mae_fourth", "share_mae_fourth_minus_raw",
    "rmse_532", "rmse_other", "rmse_delta",
)
_COUNT_FIELDS = (
    "n_532", "n_other", "n_pred", "tp_532", "tp_other", "n_common",
    "same_pred", "different_pred", "only_532", "only_other", "neither",
)
_RATIOS = ("common_dice", "same_pred_recall", "f1_532", "f1_other", "f1_delta")


def _rates(c):
    # 双空参考没有实测一致性证据。预测对实测的 F1 则沿用双空为 1 的协议。
    n = c["n_532"] + c["n_other"]
    k = c["n_common"]
    rates = dict(common_dice=2*k/n if n else None,
                 same_pred_recall=c["same_pred"]/k if k else None)
    for side in ("532", "other"):
        d = c["n_pred"] + c["n_"+side]
        rates["f1_"+side] = 2*c["tp_"+side]/d if d else 1.
    rates["f1_delta"] = rates["f1_other"] - rates["f1_532"]
    return rates


def _pair(sid, species, wave, ref, other, pred):
    oid, a, ma = ref
    oid2, b, mb = other
    key = dict(specimen_id=sid, species=species, wave=wave,
               observation_532=oid, observation_other=oid2)
    valid = ma & mb
    spans = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    na = nb = npred = 0
    ab, ap, bp = {}, {}, {}
    for lo, hi in spans:
        x, y, p = (_centres(z[lo:hi]) + lo for z in (a, b, pred))
        na += len(x)
        nb += len(y)
        npred += len(p)
        ab.update(_match(x, y))
        ap.update(_match(x, p))
        bp.update(_match(y, p))

    if not valid.any():
        reason = "no_common_support"
    elif not any(hi-lo >= 3 for lo, hi in spans):
        reason = "no_segment_of_three_bins"
    elif not (na or nb):
        reason = "no_peaks_either"
    elif not na or not nb:
        reason = "no_peaks_532" if not na else "no_peaks_other"
    elif not ab:
        reason = "no_match_within_segment_and_tolerance"
    else:
        reason = "ok"

    ai, bi = list(ab), list(ab.values())
    share_reason, shares = _norm_shares(a[ai], b[bi], ai, wave)
    peaks = []
    for k, (i, j) in enumerate(ab.items()):
        u, v = ap.get(i), bp.get(j)
        if u is not None and v is not None:
            state = "same_pred" if u == v else "different_pred"
        else:
            state = "only_532" if u is not None else "only_other" if v is not None else "neither"
        h, h2 = float(a[i]), float(b[j])
        e, e2 = abs(float(pred[i])-h), abs(float(pred[j])-h2)
        shift = 2*(j-i)
        sa, sb, sf = (None,)*3 if shares is None else tuple(float(s[k]) for s in shares)
        raw = abs(sb-sa) if shares is not None else None
        fourth = abs(sb-sf) if shares is not None else None
        peaks.append(dict(
            **key, cm_532=_axis(i), cm_other=_axis(j), shift_cm=shift, abs_shift_cm=abs(shift),
            pred_cm_532=_axis(u), pred_cm_other=_axis(v), state=state,
            height_532=h, height_other=h2, height_diff=h2-h, height_mae=abs(h2-h),
            pred_at_532=float(pred[i]), pred_at_other=float(pred[j]),
            pred_mae_532=e, pred_mae_other=e2, pred_mae_delta=e2-e,
            share_532=sa, share_other=sb, share_fourth=sf, share_mae=raw,
            share_mae_fourth=fourth,
            share_mae_fourth_minus_raw=fourth-raw if shares is not None else None))

    states = Counter(r["state"] for r in peaks)
    row = dict(**key, reason=reason, share_reason=share_reason if ab else reason,
               support_bins=int(valid.sum()), n_segments=len(spans),
               n_532=na, n_other=nb, n_pred=npred, tp_532=len(ap), tp_other=len(bp),
               n_common=len(ab))
    row.update({s: states[s] for s in _COUNT_FIELDS[6:]})
    row.update({m: _mean(r[m] for r in peaks) for m in _PAIR_METRICS[:-3]})
    for side, y in (("532", a), ("other", b)):
        row["rmse_"+side] = (float(np.sqrt(np.mean((pred[valid]-y[valid])**2)))
                             if valid.any() else None)
    row["rmse_delta"] = row["rmse_other"] - row["rmse_532"] if valid.any() else None
    eligible = reason not in ("no_common_support", "no_segment_of_three_bins")
    row.update(_rates(row) if eligible else dict.fromkeys(_RATIOS))
    return row, peaks


def _species(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["species"]].append(r)
    result = []
    for name in sorted(groups):
        group = groups[name]
        ok = [r for r in group if r["f1_532"] is not None]
        s = dict(wave=group[0]["wave"], species=name, n_pairs=len(group), n_evaluable=len(ok),
                 with_common=sum(r["n_common"] > 0 for r in group),
                 with_shares=sum(r["share_reason"] == "ok" for r in group))
        s.update({k: sum(r[k] for r in ok) for k in _COUNT_FIELDS})
        s.update(_rates(s) if ok else dict.fromkeys(_RATIOS))
        s.update({k: _mean(r[k] for r in group) for k in _PAIR_METRICS})
        result.append(s)
    return result


def _macro(wave, rows, n_boot, seed):
    metrics = _RATIOS + _PAIR_METRICS
    matrix = np.array([[s[m] for m in metrics] for s in rows], float).reshape(-1, len(metrics))
    n = len(rows)
    rng = np.random.default_rng(seed)
    # 同一次抽样的所有指标共享物种索引。每项缺失按其有效分母排除。
    weights = rng.multinomial(n, np.full(n, 1/n), n_boot).astype(float) if n else None
    if n and n_boot:
        den = weights @ np.isfinite(matrix).astype(float)
        num = weights @ np.nan_to_num(matrix)
        boot = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    for i, m in enumerate(metrics):
        vals = matrix[:, i]
        vals = vals[np.isfinite(vals)]
        draws = boot[:, i] if n_boot and len(vals) >= 2 else np.array([])
        draws = draws[np.isfinite(draws)]
        lo, hi = map(float, np.quantile(draws, [.025, .975])) if len(draws) else (None, None)
        yield dict(wave=wave, metric=m, estimate=_mean(vals), lo95=lo, hi95=hi,
                   n_species=len(vals), n_total_species=n, n_boot_valid=len(draws),
                   n_boot=n_boot, seed=seed)


def analyze_pairs(observations, predictions, *, n_boot=10000, seed=2026, expected=(238, 104)):
    """返回 pairs、peaks、species、macro、audit 五个行表。重复观测和计数不符直接报错。"""
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 0:
        raise ValueError("n_boot must be a nonnegative integer")
    data, names, seen = defaultdict(dict), {}, set()
    for r in observations:
        sid, name, oid = (r[k] for k in ("specimen_id", "species", "observation_id"))
        if not all(isinstance(x, str) and x.strip() == x and x for x in (sid, name, oid)):
            raise ValueError("specimen, species and observation IDs must be clean nonempty strings")
        if str(r["wave"]) not in ("532", "780", "785"):
            raise ValueError(f"unexpected wavelength for {sid}")
        wave = int(r["wave"])
        if oid in seen or wave in data[sid] or names.setdefault(sid, name) != name:
            raise ValueError(f"duplicate observation/specimen-wave or inconsistent species for {sid}")
        seen.add(oid)
        y, mask = np.asarray(r["y"], float), np.asarray(r["mask"])
        if y.shape != AXIS.shape or mask.shape != AXIS.shape or not np.isin(mask, (0, 1)).all():
            raise ValueError(f"expected [625] spectrum and binary mask for {oid}")
        mask = mask.astype(bool)
        if not np.isfinite(y[mask]).all():
            raise ValueError(f"invalid measured value on support for {oid}")
        data[sid][wave] = oid, y, mask

    ids = {w: {s for s in data if 532 in data[s] and w in data[s]} for w in OTHERS}
    counts = tuple(len(ids[w]) for w in OTHERS)
    if expected is not None and counts != tuple(expected):
        raise ValueError(f"check manifest for 532/780 and 532/785: got {counts}, expected {expected}")
    paired = ids[780] | ids[785]
    frozen = {}
    for s in sorted(paired):
        if s not in predictions:
            raise ValueError(f"missing frozen prediction for {s}")
        pred = np.asarray(predictions[s], dtype=float)
        if pred.shape != AXIS.shape or not np.isfinite(pred).all():
            raise ValueError(f"expected one finite [625] prediction for {s}")
        frozen[s] = pred

    out = {k: [] for k in ("pairs", "peaks", "species", "macro", "audit")}
    for w in OTHERS:
        rows = []
        for sid in sorted(ids[w]):
            row, peaks = _pair(sid, names[sid], w, data[sid][532], data[sid][w], frozen[sid])
            rows.append(row)
            out["peaks"].extend(peaks)
        by_species = _species(rows)
        out["pairs"].extend(rows)
        out["species"].extend(by_species)
        out["macro"].extend(_macro(w, by_species, n_boot, seed))
        out["audit"].append(dict(
            wave=w, n_pairs=len(rows), n_species=len(by_species), n_observations=len(seen),
            n_specimens=len(data), n_unique_paired=len(paired), n_triple=len(ids[780] & ids[785]),
            n_without_common=sum(r["n_common"] == 0 for r in rows),
            n_with_shares=sum(r["share_reason"] == "ok" for r in rows),
            n_no_support=sum(not r["support_bins"] for r in rows),
            n_matched_peaks=sum(r["n_common"] for r in rows)))
    return out
