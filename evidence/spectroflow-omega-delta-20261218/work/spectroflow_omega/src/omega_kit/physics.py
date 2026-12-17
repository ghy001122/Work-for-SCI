"""SpectroFlow-Ω 单视图物理层。仅依赖 NumPy、SciPy，不接收查询真值或参考掩码。

供体图用 d814c5b 的三态 panel，勿二次归一化 bank_rates_v1。单峰检出及
窗函数沿用 evidence/spectroflow-repair-20261216/src/anchor/anchor.py。
所有频率、中心、宽度和位移均用 cm⁻¹，峰索引以 0 起始。

训练侧折外预测或锁定推理示例（变量均来自允许的上游）::

    g = cooccurrence(panel, eligible, mu, valid=valid)
    ir = ir_windows(x, mask, mu, valid=valid)
    bounds = shift_bounds(mu, valid)
    # 每个合法族只用一次供体证据。dmu、utility 都来自一级预测。
    lines = [Line(k, mu[k]+dmu[k], width[k], height[k], utility[k], "reg")
             for k in np.flatnonzero(valid)]
    alts = alt_pool(S, bases)
    lookup = {a.source: predicted_t_value[j] for j, a in enumerate(alts)}
    m = build_menu(S, bases, lines, cap, lambda a: lookup[a.source])
    # 二级网络读取同一份 m，屏蔽 ~m.valid，再集成三种子的槽位效用。
    chosen = choose_slot(m, mean_logits)
    released = m.spectra[chosen].copy()

图和谱形只描述训练库统计及全轴几何。评价端须在参考连续有效段上重检、
重新一对一匹配。分支分数仅用于候选排序，不能直接用作跨分支仲裁分数。
"""
from dataclasses import dataclass
from typing import Callable, Iterable, NamedTuple, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks, peak_prominences

AXIS = np.arange(180., 1430., 2.)
IR = np.arange(374., 4002., 2.)
EXPERTS = ("Q1", "Q2", "R", "P", "R2", "G7", "D", "R1")


def _mask(values, shape):
    v = np.asarray(values)
    if v.shape != shape or not np.isin(v, (0, 1)).all():
        raise ValueError(f"expected binary mask {shape}")
    return v.astype(bool, copy=False)


def _centers(centers, valid):
    c = np.asarray(centers, dtype=float)
    if c.ndim != 1:
        raise ValueError("centers must be [F]")
    v = np.ones(c.shape, bool) if valid is None else _mask(valid, c.shape)
    if not ((AXIS[0] <= c[v]) & (c[v] <= AXIS[-1])).all():
        raise ValueError("active Raman center outside axis")
    return np.where(v, c, 0.), v


def _panel(incidence):
    p = np.asarray(incidence)
    if p.ndim != 2 or not np.isin(p, (-1, 0, 1)).all():
        raise ValueError("expected signed panel [family,donor], -1/0/+1")
    return p.astype(np.int8, copy=False)


def collapse_species(panel, species_columns, width):
    """[族,供体观测] → [族,训练库物种列]。命中优先，其次有效未命中，否则未知。

    已按物种汇总的 bank panel 直接传入 cooccurrence。此处列号只属于拟合库。
    """
    p = _panel(panel)
    ids = np.asarray(species_columns)
    if (not isinstance(width, (int, np.integer)) or width < 1 or
            ids.shape != (p.shape[1],) or ids.dtype.kind not in "iu" or
            np.any((ids < 0) | (ids >= width))):
        raise ValueError("invalid donor species columns")
    out = np.zeros((p.shape[0], width), np.int8)
    for col in np.unique(ids):
        z = p[:, ids == col]
        out[:, col] = np.where((z > 0).any(1), 1, -(z < 0).any(1).astype(np.int8))
    return out


class Graph(NamedTuple):
    weight: np.ndarray
    support: np.ndarray
    unknown: np.ndarray
    allowed: np.ndarray


def cooccurrence(panel, eligible, centers, family=None, valid=None, *, a=.5, lam=10.):
    """单行 [F,S]→四个 [F,F]。+1 有峰、−1 已观测无峰、0 未观测。

    每个物种占一列。eligible[S] 只含本次允许的训练库物种。输入应每族一个
    token，重复 ID 仅保留首个有效 token。排除自环、同族、相距 ≤16 和占位
    后，unknown 表示无共同支持，allowed 表示有共同支持。零权不等价于未知。
    """
    c, v = _centers(centers, valid)
    p = _panel(panel)
    fit = _mask(eligible, (p.shape[1],))
    ids = np.arange(len(c)) if family is None else np.asarray(family)
    if p.shape[0] != len(c) or ids.shape != c.shape or not fit.any():
        raise ValueError("invalid family axis or empty fitted scope")
    if (p[:, ~fit] != 0).any():
        raise ValueError("nonzero incidence outside eligible donor scope")
    if not np.isfinite([a, lam]).all() or a <= 0 or lam < 0:
        raise ValueError("expected a>0 and lambda>=0")
    _, first = np.unique(ids[v], return_index=True)
    canonical = np.zeros_like(v)
    canonical[np.flatnonzero(v)[first]] = True
    signed = np.where(canonical[:, None], p[:, fit], 0)
    hit, miss = (signed > 0).astype(np.int64), (signed < 0).astype(np.int64)
    n11, n00, n10 = hit @ hit.T, miss @ miss.T, hit @ miss.T
    support = n11 + n00 + n10 + n10.T
    neighbors = (canonical[:, None] & canonical[None, :] &
                 (np.abs(c[:, None] - c[None, :]) > 16.))
    unknown = neighbors & (support == 0)
    allowed = neighbors & (support > 0)
    odds = np.log(((n11 + a) * (n00 + a)) / ((n10 + a) * (n10.T + a)))
    weight = np.zeros_like(odds)
    weight[allowed] = (support[allowed] / (support[allowed] + lam)) * odds[allowed]
    return Graph(weight, support, unknown, allowed)


def signed_messages(graph, evidence):
    """[F,D] 预测证据 → 正、负两路 [F,D] 加权均值。无邻居为零。"""
    x = np.asarray(evidence, dtype=float)
    if x.ndim != 2 or x.shape[0] != len(graph.weight) or not np.isfinite(x).all():
        raise ValueError("expected finite predictive evidence [F,D]")
    def pool(sign):
        w = np.where(graph.allowed, np.maximum(sign * graph.weight, 0.), 0.)
        total = w.sum(1, keepdims=True)
        return (w @ x) / np.where(total > 0, total, 1.)
    return pool(1), pool(-1)


class IRWindows(NamedTuple):
    windows: np.ndarray
    valid: np.ndarray
    reasons: np.ndarray


def ir_windows(x, mask, centers, *, valid=None, artificial=None, radius=4):
    """同波数 IR 局部证据。默认最近网格 ±4 格，窗口不全时整窗置零并给原因。

    mask 为当前可见位，artificial 可选，仅用于区分来源已知的遮挡和其他缺测。
    reasons 供审计，禁止将模拟退化类型作为推理输入。有效标志须随窗口传入。
    """
    x = np.asarray(x, float)
    m = _mask(mask, IR.shape)
    if x.shape != IR.shape or not np.isfinite(x[m]).all():
        raise ValueError("invalid observed IR")
    art = np.zeros_like(m) if artificial is None else _mask(artificial, m.shape)
    if (art & m).any() or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("artificially masked samples must be hidden; invalid radius")
    c, v = _centers(centers, valid)
    out = np.zeros((len(c), 2 * radius + 1), np.float32)
    reason = np.full(len(c), "padding", dtype="U12")
    for j in np.flatnonzero(v):
        if c[j] < IR[0]:
            reason[j] = "cutoff"
            continue
        if c[j] - 2 * radius < IR[0] or c[j] + 2 * radius > IR[-1]:
            reason[j] = "edge"
            continue
        q = int(np.rint((c[j] - IR[0]) / 2))
        sl = slice(q - radius, q + radius + 1)
        missing = ~m[sl]
        if missing.any():
            if artificial is None:
                reason[j] = "missing"
            elif art[sl].any():
                reason[j] = "mixed" if (missing & ~art[sl]).any() else "artificial"
            else:
                reason[j] = "acquisition"
            continue
        out[j], reason[j] = x[sl], "ok"
    return IRWindows(out, reason == "ok", reason)


def shift_bounds(centers, valid=None, limit=8.):
    """返回 [F,2] 连续位移上下界。限轴，默认 ±8。可达命中仍须重新渲染。"""
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("expected positive shift limit")
    c, v = _centers(centers, valid)
    b = np.stack([np.maximum(-limit, AXIS[0]-c), np.minimum(limit, AXIS[-1]-c)], 1)
    return np.where(v[:, None], b, 0.)


def _spectra(values, shape):
    x = np.asarray(values, np.float32)
    if x.shape != shape or not np.isfinite(x).all() or (x < -1.e-6).any():
        raise ValueError(f"invalid prediction, expected nonnegative shape {shape}")
    return x


def peak_indices(y):
    """全预测轴上 prominence≥0.10、最小间隔 4 格。等高按原坐标顺序。"""
    y = _spectra(y, AXIS.shape)
    ix = find_peaks(y, prominence=.10)[0]
    if ix.size < 2 or np.min(np.diff(ix)) >= 4:
        return ix
    blocked, keep = np.zeros(len(y), bool), np.zeros(ix.size, bool)
    for k in np.argsort(-y[ix], kind="stable"):
        j = ix[k]
        if not blocked[j]:
            keep[k] = True
            blocked[max(0, j-3):j+4] = True
    return ix[keep]


def _profile(mu, width, height, cap):
    if (not np.isfinite([mu, width, height, cap]).all() or
            not 180. <= mu <= 1428. or width <= 0. or not 0. < height <= cap):
        return None
    z = np.abs((AXIS - float(mu)) / float(width))
    k = (.4/(1+4*z*z) + .6*np.exp(-4*np.log(2.)*z*z)) * (
        .5 + .5*np.cos(np.pi*np.clip(z-2., 0., 1.)))
    k /= max(k.sum(), 1.e-20)
    return float(height)*k/k.max() if k.max() > 0 else None


def _single(s, old, mu, width, height, cap):
    line = _profile(mu, width, height, cap)
    if line is None:
        return None
    y = (s + line).astype(np.float32)
    new = set(peak_indices(y))
    if len(new) != len(old) + 1 or not old < new:
        return None
    detected = float(AXIS[next(iter(new-old))])
    return (y, detected) if abs(detected-mu) <= 8. else None


def render_line(anchor, mu, width, height, cap):
    """兼容旧 anchor.render_line。仅允许保住所有原坐标且恰增一个 ±8 内新峰。"""
    s = _spectra(anchor, AXIS.shape)
    return _single(s, set(peak_indices(s)), mu, width, height, cap)


@dataclass(frozen=True)
class Line:
    """单峰参数。center 填实际连续中心，score 为 ADD 分支内预测排序值。"""
    family: int
    center: float
    width: float
    height: float
    score: float = 0.
    source: str = "reg"


def legacy_lines(s, bases, mu, width, valid, cap):
    """按历史顺序生成模板、半步、全步合法 Line。分数须在排序前另赋。"""
    s = _spectra(s, AXIS.shape)
    bases = _spectra(bases, (8, len(s)))
    mu, v = _centers(mu, valid)
    width = np.asarray(width, float)
    if width.shape != mu.shape or not np.isfinite(cap) or cap <= 0:
        raise ValueError("expected aligned widths and positive amplitude cap")
    old = set(peak_indices(s))
    weak = []
    for idx in (6, 7, 4):  # D, R1, R2
        ix, meta = find_peaks(bases[idx], prominence=0.)
        p = meta["prominences"]
        keep = (p > 0) & (p < .10)
        weak.append((AXIS[ix[keep]], p[keep]))
    lines, seen = [], set()
    for k in np.flatnonzero(v):
        for level in (.12, .18):
            height = min(float(cap), level)
            first = _single(s, old, mu[k], width[k], height, cap)
            if first is not None:
                break
        if first is None:
            continue
        dx, wt = [], []
        for pos, strength in weak:
            nearby = np.flatnonzero(np.abs(pos - first[1]) <= 8.)
            if nearby.size:
                q = nearby[strength[nearby].argmax()]
                dx.append(pos[q] - first[1])
                wt.append(strength[q])
        shift = float(np.average(dx, weights=wt)) if dx else 0.
        for factor, name in ((0., "template"), (.5, "half"), (1., "full")):
            if factor and abs(shift) < 1.e-8:
                continue
            center = float(mu[k]) + factor*shift
            test = first if not factor else _single(s, old, center, width[k], height, cap)
            if test is not None and test[0].tobytes() not in seen:
                seen.add(test[0].tobytes())
                lines.append(Line(int(k), center, float(width[k]), height, source=name))
    return tuple(lines)


def render_pair(s, a, b, cap):
    """同一 S 上同时叠加两个合法单峰。二者独立合法仍不足以保证共同合法。"""
    s = _spectra(s, AXIS.shape)
    if a.family == b.family or abs(a.center - b.center) <= 16.:
        return None
    old = set(peak_indices(s))
    y = s.astype(float)
    for x in (a, b):
        if _single(s, old, x.center, x.width, x.height, cap) is None:
            return None
        y += _profile(x.center, x.width, x.height, cap)
    y = y.astype(np.float32)
    new = set(peak_indices(y))
    extra = sorted(new-old)
    if not old <= new or len(extra) != 2:
        return None
    for j, k in (extra, extra[::-1]):
        if abs(AXIS[j]-a.center) <= 8. and abs(AXIS[k]-b.center) <= 8.:
            return y, (float(AXIS[j]), float(AXIS[k]))
    return None


@dataclass(frozen=True, eq=False)
class Alt:
    """整谱候选。added/removed 是全轴峰的网格索引，不能解释为 TP 或 FP。"""
    source: str
    pool: str
    y: np.ndarray
    aliases: Tuple[str, ...]
    added: Tuple[int, ...]
    removed: Tuple[int, ...]
    lost_prominence: float


def alt_pool(s, bases, residual=None):
    """K 的八个未折叠专家及可选 S′。T0/T1 互斥，均须非空，适用于所有工况。"""
    s = _spectra(s, AXIS.shape)
    bases = _spectra(bases, (8, len(s)))
    candidates = list(zip(EXPERTS, bases))
    if residual is not None:
        candidates.append(("Sprime", _spectra(residual, AXIS.shape)))
    old = peak_indices(s)
    prom = dict(zip(map(int, old), peak_prominences(s, old)[0]))
    unique = []
    for name, y in candidates:
        if np.array_equal(y, s):
            continue
        for z, aliases in unique:
            if np.array_equal(z, y):
                aliases.append(name)
                break
        else:
            unique.append((y, [name]))
    alts = []
    for y, aliases in unique:
        new = set(map(int, peak_indices(y)))
        deleted = tuple(sorted(set(prom) - new))
        if not new or len(deleted) > 1 or any(prom[j] >= .18 for j in deleted):
            continue
        alts.append(Alt(aliases[0], "T1" if deleted else "T0", y, tuple(aliases),
                        tuple(sorted(new - set(prom))), deleted,
                        float(prom[deleted[0]]) if deleted else 0.))
    return tuple(alts)


@dataclass(frozen=True, eq=False)
class Action:
    name: str
    alt: Optional[Alt] = None
    lines: Tuple[Line, ...] = ()
    detected: Tuple[float, ...] = ()


class Menu(NamedTuple):
    names: Tuple[str, ...]
    spectra: np.ndarray
    valid: np.ndarray
    actions: Tuple[Optional[Action], ...]


def build_menu(s, bases, lines: Iterable[Line], cap, alt_utility: Callable[[Alt], float],
               *, residual=None, pair=False, allow_t1=True):
    """返回固定五槽。无效谱填零且 valid=False，K 即使无检出也始终有效。

    T0/T1 各取最高预测效用再竞争，平局优先 T0、再按专家顺序。负效用 T
    仍可入槽，与 K 的最终竞争由二级决定。ADD 按 score 降序稳定贪心，
    与已入选各族连续中心需严格相隔 >16，代码会在 S 上重绘并重检。
    pair=True 用共同重检的 AB 代替 C，不增槽，也不在 AB 非法时回填 C。
    """
    s = _spectra(s, AXIS.shape)
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("expected positive amplitude cap")
    names = ("K", "T", "A", "B", "AB" if pair else "C")
    spectra = np.zeros((5, len(s)), np.float32)
    actions = [None] * 5
    spectra[0], actions[0] = s, Action("K")

    def duplicate(y):
        return any(a is not None and np.array_equal(y, z)
                   for a, z in zip(actions, spectra))

    best = {}
    for alt in alt_pool(s, bases, residual):
        if not allow_t1 and alt.pool == "T1":
            continue
        score = float(alt_utility(alt))
        if not np.isfinite(score):
            raise ValueError("nonfinite T utility")
        if alt.pool not in best or score > best[alt.pool][0]:
            best[alt.pool] = (score, alt)
    if best:
        _, t = max(best.values(), key=lambda item: (item[0], item[1].pool == "T0"))
        spectra[1], actions[1] = t.y, Action("T", alt=t)

    lines = tuple(lines)
    if any(not np.isfinite(x.score) or not isinstance(x.family, (int, np.integer))
           or x.family < 0 for x in lines):
        raise ValueError("invalid ADD score or family ID")
    old = set(peak_indices(s))
    chosen = []
    for x in sorted(lines, key=lambda item: -float(item.score)):
        if any(x.family == q.family or abs(x.center-q.center) <= 16. for q in chosen):
            continue
        rendered = _single(s, old, x.center, x.width, x.height, cap)
        if rendered is None or duplicate(rendered[0]):
            continue
        slot = 2 + len(chosen)
        spectra[slot] = rendered[0]
        actions[slot] = Action(names[slot], lines=(x,), detected=(rendered[1],))
        chosen.append(x)
        if len(chosen) == (2 if pair else 3):
            break
    if pair and len(chosen) == 2:
        result = render_pair(s, *chosen, cap)
        if result is not None and not duplicate(result[0]):
            spectra[4] = result[0]
            actions[4] = Action("AB", lines=tuple(chosen), detected=result[1])
    return Menu(names, spectra, np.array([a is not None for a in actions]), tuple(actions))


def choose_slot(menu, logits):
    """以 K 为零效用基准。掩码后任何最高分并列都保留 K，与 hard_select 相同。"""
    z = np.asarray(logits, float)
    if z.shape != (5,) or not np.isfinite(z[menu.valid]).all() or z[0] != 0.:
        raise ValueError("expected five slot utilities with K=0 and finite legal values")
    winners = np.flatnonzero(menu.valid & (z == z[menu.valid].max()))
    return int(winners[0]) if len(winners) == 1 else 0
