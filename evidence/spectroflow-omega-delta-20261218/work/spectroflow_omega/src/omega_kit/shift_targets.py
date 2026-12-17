"""仅训练侧使用。禁止从候选生成、锁定预测或部署入口导入。

传入对应训练视图的 frozen_geometry.Truth，内部按连续参考支持重检、重匹配。
templates 每个原始族一个 physics.Line，center 填未移位模板中心，宽高已锁定。
每行返回与 templates 同序的数组，可堆叠为 supervision.first_stage_loss 的
reachable、reach_known、shift_target、shift_known。reason 等仅留在训练审计表。

    labels = shift_targets(S, templates, cap, train_truth)
    usable = labels.shift_known

默认相对模板扫 ±8 内间隔 2 cm⁻¹ 的位移，含 0 和未裁切轴界内的网格点。
此处是离散可达性的近似，不证明连续区间内无解。多位移命中同一目标时仍对
真实峰位回归。另在真实目标中心重绘，若该精确位移不可行则只保留可达分类。
位置指派采用保守的一对一规则，只取族与目标两端度均为 1
的边。多个峰族争抢一个目标时不以任意次序打破并列。
"""
from collections import Counter
from typing import NamedTuple

import numpy as np

if __package__:
    from .physics import AXIS, render_line, shift_bounds
else:
    from physics import AXIS, render_line, shift_bounds


class ShiftLabels(NamedTuple):
    reachable: np.ndarray
    reach_known: np.ndarray
    shift_target: np.ndarray
    shift_known: np.ndarray
    reason: np.ndarray
    tested: np.ndarray
    scored: np.ndarray


def shift_targets(s, templates, cap, truth, *, limit=8., step=2.):
    """tested/scored 分别计全轴合法和新增峰落入可评支持的渲染次数。"""
    lines = tuple(templates)
    n = len(lines)
    if len({x.family for x in lines}) != n:
        raise ValueError("supply one unshifted template per family")
    if not np.isfinite([step, cap]).all() or step <= 0 or cap <= 0:
        raise ValueError("expected positive finite step and cap")
    bounds = shift_bounds([x.center for x in lines], limit=limit)
    steps = int(np.floor(limit/step))
    offsets = step*np.arange(-steps, steps+1)
    support = np.asarray(truth.mask, bool)
    if support.shape != AXIS.shape or not support.any():
        raise ValueError("missing reference support")
    s = np.asarray(s, np.float32)
    _, baseline, _ = truth.evaluate(s, True)
    old = {r for r, _ in baseline}
    reach = np.zeros(n, bool)
    known = np.zeros(n, bool)
    delta = np.zeros(n, np.float32)
    train = np.zeros(n, bool)
    tested, scored = np.zeros(n, int), np.zeros(n, int)
    reason = np.full(n, "no_legal", dtype="U24")
    targets = [set() for _ in lines]
    reassigned = np.zeros(n, bool)
    for j, x in enumerate(lines):
        lo, hi = bounds[j]
        for d in offsets[(offsets >= lo) & (offsets <= hi)]:
            result = render_line(s, float(x.center) + d, x.width, x.height, cap)
            if result is None:
                continue
            tested[j] += 1
            y, detected = result
            if not support[int(round((detected - AXIS[0])/2.))]:
                continue
            scored[j] += 1
            _, hits, _ = truth.evaluate(y, True)
            if len(hits) <= len(baseline):
                continue
            reach[j] = True
            gained = {r for r, _ in hits} - old
            targets[j].update(gained)
            direct = {r for r, pred in hits if pred == detected and r not in old}
            if direct != gained or len(gained) != 1:
                reassigned[j] = True
        # 无正例且有合法渲染不可评分时，不把这个族硬标为负例。
        known[j] = reach[j] or (tested[j] > 0 and tested[j] == scored[j])
    degree = Counter(r for options in targets for r in options)
    for j, options in enumerate(targets):
        if not tested[j]:
            continue
        if not known[j]:
            reason[j] = "unknown_support"
        elif not reach[j]:
            reason[j] = "no_increment"
        elif len(options) != 1:
            reason[j] = "multiple_targets"
        elif reassigned[j]:
            reason[j] = "reassigned"
        elif tested[j] != scored[j]:
            reason[j] = "incomplete_support"
        else:
            target = next(iter(options))
            shift = target - float(lines[j].center)
            if degree[target] > 1:
                reason[j] = "shared_target"
            elif not bounds[j, 0] <= shift <= bounds[j, 1]:
                reason[j] = "outside_bounds"
            else:
                # 有些偏置中心可在容差内命中，精确移至目标却与旧峰合并。
                x = lines[j]
                exact = render_line(s, target, x.width, x.height, cap)
                reason[j] = "target_not_renderable"
                if exact is None or not support[int(round((exact[1]-AXIS[0])/2.))]:
                    continue
                _, hits, _ = truth.evaluate(exact[0], True)
                if (len(hits) <= len(baseline) or (target, exact[1]) not in hits
                        or {r for r, _ in hits} - old != {target}):
                    continue
                reason[j] = "ok"
                delta[j], train[j] = shift, True
    return ShiftLabels(reach, known, delta, train, reason, tested, scored)
