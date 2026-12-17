"""SpectroFlow-Ω 的 PyTorch 网络。只提供可接线的模块，不含训练循环或训练权重。

B 为视图数，L 为 IR 窗数，F 为去重峰族数，R 为每族渲染数，T 为候选整谱数。
浮点特征与模型同 dtype、同设备；布尔掩码 True 表示可用，屏蔽处可填 NaN。
bank_rates_v1 直接输入，不要再次除以供体数。绝对波数和可观测性须由特征端编码。
上游在每个拟合范围内排除查询物种，保持原样本的所有工况同组。模型无法自行
核验缓存来源。推理端不传真实工况、物种、目标谱、目标掩码、匹配身份或补测后数据。
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as fn


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


def _mask(mask: Tensor, shape: tuple) -> None:
    if mask.dtype != torch.bool or mask.shape != shape:
        raise ValueError(f"expected boolean mask of shape {shape}")


def _observed(x: Tensor, valid: Tensor) -> Tensor:
    """先消掉 padding，再检查可观测值，避免 NaN * 0。"""
    _mask(valid, x.shape[:-1])
    result = x.masked_fill(~valid.unsqueeze(-1), 0.)
    if not torch.isfinite(result).all():
        raise ValueError("non-finite observed feature")
    return result


class AltOutput(NamedTuple):
    """[B,T]。BCE 监督丢旧事件，计数监督新增、丢失的参考峰身份数及有符号 ΔFP。"""
    loss_logit: Tensor
    gained: Tensor
    lost: Tensor
    delta_fp: Tensor
    valid: Tensor

    @property
    def delta_tp(self) -> Tensor:
        return self.gained - self.lost

    def utility(self, loss_cost: float = .50, fp_cost: float = .35) -> Tensor:
        """T0/T1 共同效用。每行先查 valid.any()，无候选时屏蔽 T，禁止与 ADD 分数混排。"""
        value = self.delta_tp - loss_cost * self.lost - fp_cost * self.delta_fp
        return value.masked_fill(~self.valid, -torch.inf)


class FirstStage(NamedTuple):
    """无效处为零，训练及排序必须使用对应掩码。family_token 可复用以给新渲染打分。"""
    keep_risk_logits: Tensor  # [B,2] 当前零命中、有检出且零命中
    alt: AltOutput
    family_logit: Tensor      # [B,F] 族间排序
    reachable_logit: Tensor   # [B,F] 可新增匹配
    shift_cm: Tensor          # [B,F] 相对模板位移，单位 cm⁻¹
    family_token: Tensor      # [B,F,H]


class PhysASUNet(nn.Module):
    """一级独立头。共享当前 IR、掩码与 Smooth 摘要，各头不读取其他动作的输出。

    family 中每个唯一峰族只保留一次，包含供体比例、线宽、专家支持与几何信息。
    图边用 physics.cooccurrence 的 weight、allowed、unknown，约定 [b,j,k] 表示
    k→j。正负消息分别汇聚；缺共同支持的边只进未知比例，不能当作负证据。
    ir 为含坐标的跨带 token，local_ir 为 physics.ir_windows 的完整同波数局部窗。
    低于截止或窗口缺测时 local_valid=False，仍可用其它可观测频带提供跨带证据。
    alt 来自 physics.alt_pool，T0/T1 两种工况都可用，重复整谱只保留一行。

    训练标签限本级合法训练范围。KEEP 按当前 Smooth 的两项风险作 BCE。ALT
    用整谱重新匹配的身份差和 FP 差，T0 也实际计损失。每个可评峰族只计一次
    安全成功标签，含全负视图的 BCE 加有正族视图的组内排序。位移第一步监督
    合法渲染可新增匹配，第二步只在相对 K 未匹配、指派唯一且可达的目标上用
    Huber 拟合真实位置减模板中心。未确认结果的项屏蔽，不作负样本。位移头与
    可达性头共享族特征，门控与否由预先锁定的规则决定。宽度沿用供体。
    """

    def __init__(self, *, ir_dim: int, context_dim: int, family_dim: int,
                 alt_dim: int, render_dim: int, hidden: int = 32, heads: int = 4,
                 local_dim: int = 9):
        super().__init__()
        if heads < 1 or hidden < 1 or hidden % heads:
            raise ValueError("hidden must be a positive multiple of heads")
        self.ir = nn.Sequential(nn.Linear(ir_dim, hidden), nn.SiLU())
        self.shared = _mlp(context_dim + hidden + 1, hidden, hidden)
        self.keep = _mlp(hidden, hidden, 2)
        self.alt = _mlp(hidden + alt_dim + 1, hidden, 4)
        self.node = _mlp(family_dim + local_dim + 1 + hidden, hidden, hidden)
        self.message = _mlp(3 * hidden + 3, hidden, hidden)
        self.cross = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.family_score = nn.Linear(hidden, 1)
        self.reachable = nn.Linear(hidden, 1)
        self.shift = _mlp(hidden, hidden, 1)
        self.render = _mlp(hidden + render_dim, hidden, 1)

    def _messages(self, node: Tensor, valid: Tensor, edge_weight: Tensor,
                  edge_known: Tensor, edge_unknown: Tensor) -> Tensor:
        b, f, _ = node.shape
        _mask(edge_known, (b, f, f))
        _mask(edge_unknown, (b, f, f))
        links = valid[:, :, None] & valid[:, None, :]
        links = links & ~torch.eye(f, dtype=torch.bool, device=node.device)
        known, unknown = edge_known & links, edge_unknown & links
        if (known & unknown).any():
            raise ValueError("edge cannot be both known and unknown")
        w = _observed(edge_weight.unsqueeze(-1), known).squeeze(-1)
        pooled = []
        sizes = []
        for signed in (w.relu(), (-w).relu()):
            total = signed.sum(-1, keepdim=True)
            denominator = torch.where(total > 0., total, torch.ones_like(total))
            pooled.append(torch.bmm(signed / denominator, node))
            sizes.append(total.log1p())
        frac = unknown.sum(-1, keepdim=True).to(node.dtype)
        frac = frac / (known | unknown).sum(-1, keepdim=True).clamp_min(1)
        return self.message(torch.cat([node, *pooled, *sizes, frac], -1))

    def forward(self, *, ir: Tensor, ir_valid: Tensor, context: Tensor,
                family: Tensor, family_valid: Tensor, local_ir: Tensor, local_valid: Tensor,
                edge_weight: Tensor, edge_known: Tensor, edge_unknown: Tensor,
                shift_bounds: Tensor, alt: Tensor, alt_valid: Tensor, is_t1: Tensor) -> FirstStage:
        """ir [B,L,Di], ir_valid [B,L], context [B,Dc], family [B,F,Df],
        family_valid 与 local_valid [B,F], local_ir [B,F,9], 三个 edge_* [B,F,F],
        shift_bounds [B,F,2] 为相对位移上下限，来自 physics.shift_bounds。
        alt [B,T,Dt], alt_valid 与 is_t1 [B,T]。允许 F、T、L 为 0。
        """
        b, f, _ = family.shape
        if (context.ndim != 2 or context.shape[0] != b or not torch.isfinite(context).all()
                or shift_bounds.shape != (b, f, 2)):
            raise ValueError("invalid context or shift_bounds")
        _mask(family_valid, (b, f))
        _mask(local_valid, (b, f))
        _mask(is_t1, alt.shape[:2])
        tokens = self.ir(_observed(ir, ir_valid)).masked_fill(~ir_valid.unsqueeze(-1), 0.)
        observed = ir_valid.sum(1, keepdim=True)
        mean = tokens.sum(1) / observed.clamp_min(1)
        absent = observed == 0
        common = self.shared(torch.cat([context, mean, absent.to(mean.dtype)], -1))

        # 无效整谱不进损失。T0 和 T1 只在替换分支内竞争。
        t = _observed(alt, alt_valid)
        features = torch.cat([common[:, None].expand(-1, t.size(1), -1),
                              t, is_t1.unsqueeze(-1).to(t.dtype)], -1)
        loss, gain, lost, dfp = self.alt(features).unbind(-1)
        repl = AltOutput(loss.masked_fill(~alt_valid, 0.),
                         fn.softplus(gain).masked_fill(~alt_valid, 0.),
                         fn.softplus(lost).masked_fill(~alt_valid, 0.),
                         dfp.masked_fill(~alt_valid, 0.), alt_valid)

        local = local_valid & family_valid
        desc = torch.cat([_observed(family, family_valid), _observed(local_ir, local),
                          local.unsqueeze(-1).to(family.dtype),
                          common[:, None].expand(-1, f, -1)], -1)
        node = self.node(desc)
        query = node + self._messages(node, family_valid, edge_weight, edge_known, edge_unknown)
        if f:
            # 全缺行只开放一个空 token，然后显式消掉其偏置。其余行不见此 token。
            keys = torch.cat([tokens, tokens.new_zeros(b, 1, tokens.size(-1))], dim=1)
            valid = torch.cat([ir_valid, absent], dim=1)
            attended, _ = self.cross(query, keys, keys, key_padding_mask=~valid,
                                     need_weights=False)
            query = query + attended.masked_fill(absent.unsqueeze(-1), 0.)
        h = self.norm(query).masked_fill(~family_valid.unsqueeze(-1), 0.)
        lo, hi = _observed(shift_bounds, family_valid).unbind(-1)
        if (lo > hi).any():
            raise ValueError("reversed shift bounds")
        fraction = (self.shift(h).squeeze(-1).tanh() + 1.) * .5
        shift = torch.lerp(lo, hi, fraction).clamp(min=lo, max=hi)
        rank = self.family_score(h).squeeze(-1).masked_fill(~family_valid, 0.)
        reach = self.reachable(h).squeeze(-1).masked_fill(~family_valid, 0.)
        return FirstStage(self.keep(common), repl, rank, reach, shift, h)

    def score_renders(self, family_token: Tensor, renders: Tensor, valid: Tensor) -> Tensor:
        """[B,F,H], [B,F,R,Dr], [B,F,R] → 同族内 logits [B,F,R]，无效位置填零。

        传入按实际中心重渲染、全轴重检、去重后的特征与合法掩码。训练监督为
        每次渲染的实际安全成功，先在各族内平均，再按族计权。按 valid 排除非法项，
        跳过没有有效渲染的族，各族胜者再按 family_logit 排序并检查间距。
        三种子的位移先求均值再渲染，重评分时给三个模型同一套渲染特征。
        """
        features = _observed(renders, valid)
        h = family_token.unsqueeze(2).expand(-1, -1, features.size(2), -1)
        return self.render(torch.cat([h, features], -1)).squeeze(-1).masked_fill(~valid, 0.)


class SlotOutput(NamedTuple):
    logits: Tensor
    valid: Tensor
    probabilities: Tensor


class FiveSlotArbiter(nn.Module):
    """二级 K/T/A/B/C 决策。K 相对效用固定为 0。T 独立打分，三个 ADD 同权共享。

    一级特征只读。输入为合法折外预测、当前可观测摘要和重渲染后的几何特征。
    传 logits 与 valid 给 DP，训练标签由重检后的完整谱独立生成。不要再把概率
    作为 logits 传入。三种子对齐相同候选后用 budget_dp.hard_select 平均 logits，任意最高并列回 K。
    任何全局约束、去重与实际预算达标均须由外部流程检查。
    """

    def __init__(self, context_dim: int, alt_dim: int, add_dim: int, hidden: int = 16):
        super().__init__()
        self.alt = _mlp(context_dim + alt_dim, hidden, 1)
        self.add = _mlp(context_dim + add_dim, hidden, 1)

    def forward(self, context: Tensor, alt: Tensor, add: Tensor, valid: Tensor) -> SlotOutput:
        """[B,Dc], [B,Dt], [B,3,Da], [B,5] → 三个 [B,5]。K 必须有效。"""
        b = context.size(0)
        _mask(valid, (b, 5))
        if not valid[:, 0].all():
            raise ValueError("KEEP must be available in every view")
        c = _observed(context.detach(), valid[:, 0])
        t = _observed(alt.detach(), valid[:, 1])
        a = _observed(add.detach(), valid[:, 2:])
        t_score = self.alt(torch.cat([c, t], -1))
        a_score = self.add(torch.cat([c[:, None].expand(-1, 3, -1), a], -1)).squeeze(-1)
        raw = torch.cat([torch.zeros_like(t_score), t_score, a_score], -1)
        logits = raw.masked_fill(~valid, -torch.inf)
        return SlotOutput(logits, valid, logits.softmax(-1))


class QualityModulator(nn.Module):
    """可选 P1。调整 Smooth 的两项混合系数，只将新谱作为 T 来源，K 始终保留。

    quality [B,D] 仅用当前分频带质量、缺口位置、连续段噪声、专家分歧等，
    base_ab [B,2] 为原 Smooth 的 a,b。输出 [B,2]。有界 logit 残差以乘赔率实现，
    端点 0/1 不动，初始化为精确恒等。可用训练侧支持段的谱误差监督。折外生成
    新谱后须重检、重算保护和损益。若更改 ADD 父谱，还需完整重建相关原子。
    """

    def __init__(self, quality_dim: int, hidden: int = 16):
        super().__init__()
        self.delta = _mlp(quality_dim, hidden, 2)
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, quality: Tensor, base_ab: Tensor) -> Tensor:
        if (base_ab.shape != (quality.size(0), 2) or not torch.isfinite(quality).all()
                or not ((base_ab >= 0.) & (base_ab <= 1.)).all()):
            raise ValueError("invalid quality features or Smooth coefficients")
        odds_factor = torch.exp(3. * self.delta(quality).tanh())
        num = base_ab * odds_factor
        return num / ((1. - base_ab) + num)


class VOIOutput(NamedTuple):
    risk_logits: Tensor               # [B,3] 无峰零命中、有峰零命中、有命中
    conditional_logits: Tensor        # [B,6] 前两列、后四列分别在组内做 CE
    event_probability: Tensor         # [B,6] 无条件联合事件概率
    gained: Tensor                    # [B]
    lost: Tensor                      # [B]
    delta_fp: Tensor                  # [B]

    @property
    def risk(self) -> Tensor:
        """[B,2] 当前无命中概率、有峰但零命中概率。"""
        p = self.risk_logits.softmax(-1)
        return torch.stack([p[:, :2].sum(-1), p[:, 1]], -1)

    @property
    def delta_tp(self) -> Tensor:
        return self.gained - self.lost

    def priority(self, expected_df1: Tensor, event_weight: float = .05,
                 tp_weight: float = .02, fp_cost: float = .02) -> Tensor:
        """[B]，按降序排序。expected_df1 来自训练侧锁定的六类边际收益，见 expected_df1。

        严禁传入真实 ΔF1、物种频数或补测后特征。物种等权可用于拟合与评分。
        这些系数是初始设计，任何调整均需完整训练侧留出，不可在外测队列挑选。
        """
        if expected_df1.shape != self.delta_fp.shape or not torch.isfinite(expected_df1).all():
            raise ValueError("need one finite predicted gain per view")
        direction = self.event_probability[:, 0] - self.event_probability[:, 2]
        return expected_df1 + event_weight * direction + tp_weight * self.delta_tp - fp_cost * self.delta_fp


class DirectionalVOI(nn.Module):
    """当前风险和有向补测转移双头。输入 [B,D] 严格限定为补测前可得量。

    用同一锁定预测器在训练侧的退化/原始 IR 折外配对打标。当前风险三类见
    VOIOutput。另一头在当前零命中时二选一 (0→有, 0→0)，在当前有命中时
    四选一 (有→0, 仍有且 TP 增, 仍有且 TP 减, 仍有且 TP 不变)。分别用对应组
    的交叉熵，空组跳过。新增和丢失按匹配的参考峰身份集合差计数，ΔFP 带符号。
    计数损失直接监督期望值，可加净 ΔTP。更换预测器后必须重新生成全部标签。
    """

    def __init__(self, feature_dim: int, hidden: int = 32):
        super().__init__()
        self.encoder = _mlp(feature_dim, hidden, hidden)
        self.current = nn.Linear(hidden, 3)
        self.transition = nn.Linear(hidden, 12)

    def forward(self, x: Tensor) -> VOIOutput:
        if x.ndim != 2 or not torch.isfinite(x).all():
            raise ValueError("need finite pre-recovery features [B,D]")
        h = self.encoder(x)
        risk = self.current(h)
        logits, counts, dfp = self.transition(h).split([6, 5, 1], dim=-1)
        p = risk.softmax(-1)
        zero = p[:, :2].sum(-1, keepdim=True)
        events = torch.cat([zero * logits[:, :2].softmax(-1),
                            p[:, 2:] * logits[:, 2:].softmax(-1)], -1)
        # 方向事件至少净变一个 TP。仍有命中时，允许新增与丢失身份相互抵消。
        up, down, more, less, churn = fn.softplus(counts).unbind(-1)
        shared = events[:, 3:].sum(-1) * churn
        gain = events[:, 0] * (1 + up) + events[:, 3] * (1 + more) + shared
        lost = events[:, 2] * (1 + down) + events[:, 4] * (1 + less) + shared
        return VOIOutput(risk, logits, events, gain, lost, dfp.squeeze(-1))


def expected_df1(out: VOIOutput, frozen_means: Tensor) -> Tensor:
    """[B,6] 联合事件概率乘训练侧冻结 [6]，返回 [B]，供 out.priority(...) 使用。"""
    if (frozen_means.shape != (6,) or not torch.isfinite(frozen_means).all()
            or (frozen_means.abs() > 1.).any()):
        raise ValueError("need six finite frozen training means")
    return out.event_probability @ frozen_means.detach().to(out.event_probability)
