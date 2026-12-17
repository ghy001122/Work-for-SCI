"""二级仲裁，fp130。部署时只调用 hard_select。

每个训练范围用合法折外重渲染的实际谱和分段匹配计数构建独立 Panel。
网络可分小批前向再按原顺序拼合。每次在完整面板上计算一次 DP、更新一次
模型并更新一次对偶变量。任何时候都不要把 Panel 作为网络特征。

    dual = torch.zeros(3, device=panel.valid.device, dtype=torch.float64)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = arbiter(context, alt, add, valid).logits  # [V,5]，K 恒为 0
        report = panel.objective(logits, dual)
        report.loss.backward()
        torch.nn.utils.clip_grad_norm_(arbiter.parameters(), 1.)
        optimizer.step()
        dual = dual_step(dual, report.gap)

逐步保存更新前的概率期望、约束差和更新前后乘子。K 原点与三种子最终
硬选单独复算。训练期满足期望约束不保证硬选或外折合规。
"""
from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from torch import Tensor


CONDITIONS = ("clean", "mask10", "mask25", "snr20", "snr10")
SEEDS = (2026, 2027, 2028)
LIMITS = (1.171, 0.96, 550 / 640)
COSTS = (0.05, 0.05, 0.01, 0.01)


@dataclass(frozen=True)
class Report:
    """返回值保留在面板设备上。记录日志时先 detach。

    cell_f1 [5,S] 对各物种×工况分别汇总匹配计数后计算。
    condition_f1 [5] 按 CONDITIONS 排序，物种等权。
    rates 和有符号 gap [3] 依次为正常宏 FP、退化宏 FP、退化每视图 FP
    及其相对 LIMITS 的超额。degraded_fp 和 degraded_tp 为当前范围原始总数。
    penalty [4] 依次为丢失旧匹配数、新增空谱指示、有峰零命中指示和 FP 数，
    各项均按 30/70 加权宏平均，尚未乘惩罚系数。仅训练目标返回非空 loss。
    """
    cell_f1: Tensor
    condition_f1: Tensor
    clean_f1: Tensor
    degraded_f1: Tensor
    rates: Tensor
    gap: Tensor
    degraded_fp: Tensor
    degraded_tp: Tensor
    penalty: Tensor
    loss: Tensor | None


def _mask(valid, device):
    mask = torch.as_tensor(valid, device=device)
    if (mask.dtype != torch.bool or mask.ndim != 2 or mask.shape[1] != 5
            or mask.shape[0] == 0 or not mask[:, 0].all()):
        raise ValueError("valid must be boolean [V,5] with K present in every view")
    return mask


def _masked_logits(logits, valid):
    if (not isinstance(logits, Tensor) or not logits.is_floating_point()
            or logits.shape != valid.shape or logits.device != valid.device):
        raise ValueError("floating logits must match valid shape and device")
    x = logits.to(torch.float64).masked_fill(~valid, -torch.inf)
    if not torch.isfinite(x[valid]).all() or (x[:, 0] != 0).any():
        raise ValueError("need finite legal utilities and exact zero K")
    return x


@torch.no_grad()
def hard_select(seed_logits, valid):
    """对齐同一菜单后返回每视图选中槽位的 long 张量。

    seed_logits 是 2026、2027、2028 三个整数键到 [V,5] 原始效用的映射。
    valid [V,5] 是三者共享的预测端合法掩码。调用前核对行和候选谱对齐。
    只有唯一严格胜者可编辑，最高并列回 K。不得输入物种、参考支持、真值、
    对偶变量或测试集剩余预算。
    """
    if set(seed_logits) != set(SEEDS):
        raise ValueError("expected exactly seeds 2026, 2027, 2028")
    valid = _mask(valid, seed_logits[SEEDS[0]].device)
    x = torch.stack([_masked_logits(seed_logits[s], valid) for s in SEEDS]).mean(0)
    value, pick = x.max(dim=1)
    tied = (x == value[:, None]).sum(1) > 1
    return pick.masked_fill(tied, 0)


def _dual(value, like):
    x = torch.as_tensor(value, device=like.device, dtype=torch.float64).detach()
    if x.shape != (3,) or not torch.isfinite(x).all() or (x < 0).any():
        raise ValueError("three finite nonnegative dual variables required")
    return x


@torch.no_grad()
def dual_step(dual, gap, lr=0.05):
    """用本轮完整面板前向得到的 report.gap 做一次投影梯度上升。

    每次模型更新后调用一次，返回无梯度的新乘子。负超额可以降低乘子至零。
    """
    if (gap.shape != (3,) or not torch.isfinite(gap).all()
            or not math.isfinite(lr) or lr <= 0):
        raise ValueError("need three finite gaps and positive finite dual step")
    return (_dual(dual, gap) + lr * gap.double()).clamp_min(0.)


def _counts(x, ok):
    y = torch.as_tensor(x, device=ok.device).detach()
    if y.shape != ok.shape or y.dtype == torch.bool or y.is_complex():
        raise ValueError("misaligned count labels or invalid dtype")
    y = y.masked_fill(~ok, 0)
    if not torch.isfinite(y).all() or (y < 0).any() or (y != y.long()).any():
        raise ValueError("valid labels must be nonnegative integer counts")
    return y.long()


class Panel:
    """完整训练面板，或离线 G1 复算面板。

    roster 独立取自切分清单，格式为 {标本编号: 物种编号}。species、specimen、
    condition 为 V 行对齐的编号序列，每件必须包含 CONDITIONS 各一行。
    n_ref [V] 是逐件参考峰数，同件五个视图共享。tp、fp、lost [V,5]
    分别为绝对 TP、绝对 FP、相对 K 重配后丢失的原参考峰身份数。即使净
    TP 不变，丢失身份仍须计数。valid [V,5] 是预测侧布尔掩码，K 恒有效。
    仅屏蔽槽的标签可用占位符，禁止按参考支持或命中与否删除合法动作。
    device 与仲裁器保持一致。所有计数和标签固定，不参与反向传播。
    """
    def __init__(self, species, specimen, condition, n_ref, tp, fp, lost, valid,
                 *, roster, device=None):
        self.valid = _mask(valid, device).clone()
        device = self.valid.device
        v = len(self.valid)
        if (not roster or v != len(CONDITIONS) * len(roster)
                or any(len(x) != v for x in (species, specimen, condition))):
            raise ValueError("incomplete scope or misaligned panel")
        nr = _counts(n_ref, self.valid[:, 0])
        self.tp, self.fp, lost = [_counts(y, self.valid) for y in (tp, fp, lost)]
        keep_tp = self.tp[:, :1]
        gained = self.tp - keep_tp + lost
        bad = ((self.tp > nr[:, None]) | (lost > keep_tp) |
               (gained < 0) | (gained > nr[:, None] - keep_tp))
        if (bad & self.valid).any() or lost[:, 0].any():
            raise ValueError("impossible old/new hit identities or reference count")

        self.species_order = tuple(dict.fromkeys(roster.values()))
        by_cell = {(c, s): [] for c in CONDITIONS for s in self.species_order}
        seen, refs = set(), {}
        for i, (s, j, c, n) in enumerate(zip(species, specimen, condition, nr.tolist())):
            if (j not in roster or roster[j] != s or c not in CONDITIONS
                    or (j, c) in seen or refs.setdefault(j, n) != n):
                raise ValueError("wrong scope, repeated view or inconsistent reference")
            seen.add((j, c))
            by_cell[c, s].append(i)

        # Each cell gets one independent DP. Padding is an identity transition.
        groups = list(by_cell.values())
        length = max(map(len, groups))
        rows = torch.tensor([g + [0] * (length - len(g)) for g in groups],
                            dtype=torch.long, device=device)
        size = torch.tensor(list(map(len, groups)), device=device)
        active = torch.arange(length, device=device)[None, :] < size[:, None]
        self._rows, self._size, self._active = rows, size, active
        self._tp = self.tp[rows] * active[..., None]
        k = (self.tp + self.fp)[rows] * active[..., None]
        n = (nr[rows] * active).sum(1)
        k_max = int(k.amax(2).sum(1).max().item())
        axis = torch.arange(k_max + 1, device=device)
        offset = axis - k[..., None]
        self._index = offset.clamp_min(0)
        self._possible = offset >= 0
        self._group = torch.arange(len(groups), device=device)[:, None, None]
        self._factor = 2. / (n[:, None] + axis).double().clamp_min(1)
        self._empty_ref = n == 0
        self._start = (axis == 0).double().expand(len(groups), -1)
        self._pad = self._start.new_tensor([1., 0., 0., 0., 0.])
        empty = self.tp + self.fp == 0
        newly_empty = empty & ~empty[:, :1]
        misleading = (~empty) & (self.tp == 0)
        self._events = torch.stack((lost, newly_empty.long(), misleading.long(),
                                    self.fp, self.tp), dim=-1).double()
        self._degraded_views = 4 * len(roster)

    def _dp(self, p):
        # A shift for each slot is equivalent to convolution after combining
        # slots with equal k. Both right-hand sides read the OLD z and m.
        q = torch.where(self._active[..., None], p[self._rows], self._pad)
        z, m = self._start, torch.zeros_like(self._start)
        for i in range(q.shape[1]):
            w = q[:, i, :, None] * self._possible[:, i]
            ix = self._index[:, i]
            old_z, old_m = z[self._group, ix], m[self._group, ix]
            z = (w * old_z).sum(1)
            m = (w * (old_m + old_z * self._tp[:, i, :, None])).sum(1)
        score = torch.where(self._empty_ref, z[:, 0], (m * self._factor).sum(1))
        return score.reshape(len(CONDITIONS), -1)

    def _report(self, p, dual=None, costs=COSTS):
        cell = self._dp(p)
        cf = cell.mean(1)
        clean, degraded = cf[0], cf[1:].mean()
        expected = (p[..., None] * self._events).sum(1)
        total = (expected[self._rows] * self._active[..., None]).sum(1)
        macro = (total / self._size[:, None]).reshape(5, -1, 5).mean(1)
        deg_total = total.reshape(5, -1, 5)[1:].sum((0, 1))
        rates = torch.stack((macro[0, 3], macro[1:, 3].mean(),
                             deg_total[3] / self._degraded_views))
        gap = rates - rates.new_tensor(LIMITS)
        penalty = 0.30 * macro[0, :4] + 0.70 * macro[1:, :4].mean(0)
        loss = None
        if dual is not None:
            if len(costs) != 4 or any(not math.isfinite(c) or c < 0 for c in costs):
                raise ValueError("four finite nonnegative costs required")
            loss = (-0.30 * clean - 0.70 * degraded
                    + penalty.dot(p.new_tensor(costs)) + _dual(dual, p).dot(gap))
        return Report(cell, cf, clean, degraded, rates, gap,
                      deg_total[3], deg_total[4], penalty, loss)

    def objective(self, logits, dual, *, temperature=1., costs=COSTS):
        """逐视图独立互斥选择下的精确期望 F1 与拉格朗日约束。
        初始 dual 为三维零向量。仅概率可导，检峰、排序和计数保持固定。
        """
        if dual is None or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("dual and positive finite temperature required")
        x = _masked_logits(logits, self.valid)
        p = torch.softmax(x / temperature, dim=1)
        return self._report(p, dual, costs)

    @torch.no_grad()
    def hard_score(self, picks):
        """只用于离线核对。正式结果另从硬发布的实际谱独立重评分。"""
        pick = torch.as_tensor(picks, device=self.valid.device)
        if (pick.shape != (len(self.valid),) or pick.dtype != torch.long
                or (pick < 0).any() or (pick >= 5).any()
                or not self.valid.gather(1, pick[:, None]).all()):
            raise ValueError("expected one legal long slot per view")
        return self._report(torch.nn.functional.one_hot(pick, 5).double())

    @torch.no_grad()
    def minimum_rates(self):
        """训练侧诊断。逐视图选最小 FP 得到无 TP 要求时的三项下界。
        若任一项仍超限，则固定菜单无可行解。禁止发布这些真值选择。
        """
        floor = self.fp.double().masked_fill(~self.valid, torch.inf).argmin(1)
        return self.hard_score(floor).rates
