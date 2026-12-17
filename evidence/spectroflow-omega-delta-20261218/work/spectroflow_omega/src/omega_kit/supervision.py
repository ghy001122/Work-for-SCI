"""仅从训练入口导入。先用 neural.py 对预测端输入前向，再把输出和独立标签送入这里。
所有标签、可评性掩码和权重只在损失中使用。权重只用该拟合范围的训练侧信息。
每项先在视图内等权平均，再对有监督的视图作加权平均。缺监督项返回可微零。
"""

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as fn

if __package__:
    from .neural import FirstStage, VOIOutput, expected_df1
else:
    from neural import FirstStage, VOIOutput, expected_df1


def _target(y, mask, like, *, binary=False):
    if mask.dtype != torch.bool or mask.shape != like.shape or y.shape != like.shape:
        raise ValueError("prediction, boolean supervision mask and target must align")
    t = y.detach().to(like).masked_fill(~mask, 0.)
    if not torch.isfinite(t).all() or (binary and not ((t == 0.) | (t == 1.)).all()):
        raise ValueError("invalid supervised label")
    return t


def _weights(weight, like):
    if weight is None:
        return like.new_ones(like.size(0))
    w = weight.detach().to(like)
    if w.shape != (like.size(0),) or (w < 0).any() or not torch.isfinite(w).all():
        raise ValueError("need nonnegative finite row weights [B]")
    return w


def _reduce(loss, mask, weight):
    loss = loss.masked_fill(~mask, 0.)
    if loss.ndim > 1:
        count = mask.flatten(1).sum(1)
        loss = loss.flatten(1).sum(1) / count.clamp_min(1)
        mask = count > 0
    w = weight.masked_fill(~mask, 0.)
    total = w.sum()
    return (loss * w).sum() / torch.where(total > 0, total, torch.ones_like(total))


def _binary(x, y, mask):
    t = _target(y, mask, x, binary=True)
    return fn.binary_cross_entropy_with_logits(x.masked_fill(~mask, 0.), t, reduction="none")


def _huber(x, y, mask, w):
    t = _target(y, mask, x)
    return _reduce(fn.huber_loss(x.masked_fill(~mask, 0.), t, reduction="none"), mask, w)


class StageLoss(NamedTuple):
    loss: Tensor
    add: Tensor
    alt: Tensor
    keep: Tensor
    terms: dict


def first_stage_loss(out: FirstStage, render_logits: Tensor, *,
                     keep_risk: Tensor, keep_known: Tensor,
                     alt_gained: Tensor, alt_lost: Tensor, alt_dfp: Tensor, alt_known: Tensor,
                     family_safe: Tensor, family_known: Tensor,
                     reachable: Tensor, reach_known: Tensor,
                     shift_target: Tensor, shift_known: Tensor,
                     render_safe: Tensor, render_known: Tensor, weight=None) -> StageLoss:
    """一级并行损失。所有 *_known 是布尔监督掩码，含输入合法性和标签可评性。

    keep_risk 与 keep_known [B,2] 依次为零命中、有峰零命中。alt_* [B,T] 对应
    相对 K 的新增、丢失匹配身份数和有符号 ΔFP。family_*、reach*、shift_*
    均 [B,F]。family_safe 是该族任一合法渲染安全成功。若无正例但仍有未知
    渲染，不能据此打负标。reachable 只按物理可达并可新增匹配标记，shift_target
    为唯一可达目标减模板中心，单位 cm⁻¹。render_* [B,F,R] 是具体渲染的实际
    安全成功，按族归一。权重 weight [B] 可省略。所有 Huber 的 delta=1。
    """
    w = _weights(weight, out.family_logit)
    terms = {}
    keep = _reduce(_binary(out.keep_risk_logits, keep_risk, keep_known), keep_known, w)
    terms["keep"] = keep
    alt = out.alt
    if alt_known.dtype != torch.bool or alt_known.shape != alt.valid.shape:
        raise ValueError("invalid ALT supervision mask")
    av = alt_known & alt.valid
    for i, target in enumerate((alt_gained, alt_lost, alt_dfp)):
        observed = _target(target, av, alt.loss_logit)
        if (observed != observed.round()).any() or (i < 2 and (observed < 0).any()):
            raise ValueError("expected integer ALT counts with nonnegative gains and losses")
    terms["loss_event"] = _reduce(_binary(alt.loss_logit, alt_lost > 0, av), av, w)
    terms["gained"] = _huber(alt.gained, alt_gained, av, w)
    terms["lost"] = _huber(alt.lost, alt_lost, av, w)
    terms["dfp"] = _huber(alt.delta_fp, alt_dfp, av, w)
    alt_loss = sum(terms[k] for k in ("loss_event", "gained", "lost", "dfp")) / 4

    rank = out.family_logit
    terms["safe"] = _reduce(_binary(rank, family_safe, family_known), family_known, w)
    pos = family_known & (family_safe == 1)
    has_pos = pos.any(1)
    # BCE 覆盖全负菜单。只在有正例行计算分组 CE，多正例等权。
    if has_pos.any():
        available = family_known[has_pos]
        logits = rank[has_pos].masked_fill(~available, -torch.inf)
        nll = -logits.log_softmax(-1).masked_fill(~pos[has_pos], 0.)
        terms["rank"] = _reduce(nll, pos[has_pos], w[has_pos])
    else:
        terms["rank"] = rank.masked_fill(~family_known, 0.).sum() * 0.
    terms["reach"] = _reduce(_binary(out.reachable_logit, reachable, reach_known), reach_known, w)
    if (shift_known & (~reach_known | (reachable != 1))).any():
        raise ValueError("shift targets must be uniquely assigned reachable positives")
    terms["shift"] = _huber(out.shift_cm, shift_target, shift_known, w)
    per_render = _binary(render_logits, render_safe, render_known)
    per_family = per_render.masked_fill(~render_known, 0.).sum(-1) / render_known.sum(-1).clamp_min(1)
    terms["render"] = _reduce(per_family, render_known.any(-1), w)
    add = sum(terms[k] for k in ("safe", "rank", "reach", "shift", "render")) / 5
    return StageLoss(add + alt_loss + .25 * keep, add, alt_loss, keep, terms)


class VOILoss(NamedTuple):
    loss: Tensor
    risk: Tensor
    transition: Tensor
    counts: Tensor
    event: Tensor  # [B]，无效行为 -1，类别顺序同 neural.DirectionalVOI


def voi_loss(out: VOIOutput, *, tp: Tensor, fp: Tensor, gained: Tensor, lost: Tensor,
             delta_fp: Tensor, valid: Tensor, weight=None) -> VOILoss:
    """仅对同一冻结预测器的合法折外配对计算。所有标签、valid 和可选权重均 [B]。

    tp、fp 是当前预测计数，gained、lost 是补测相对当前的匹配身份集合差，
    delta_fp 是有符号变化量。返回当前风险 CE、有向条件 CE、四种计数 Huber
    均值及三项之和。转移标签也供 event_means 在同一训练范围内使用。
    """
    w = _weights(weight, out.delta_fp)
    t, f, g, l, d = [_target(x, valid, out.delta_fp) for x in (tp, fp, gained, lost, delta_fp)]
    counts = torch.stack([t, f, g, l, f + d, t - l])
    if (counts < 0).any() or (counts != counts.round()).any():
        raise ValueError("impossible or noninteger paired counts")
    zero = t == 0
    risk_label = torch.where(zero, (f > 0).long(), 2)
    change = g - l
    after_zero = (t + change) == 0
    event = torch.where(zero, after_zero.long(),
                        torch.where(after_zero, 2, torch.where(change > 0, 3,
                                                               torch.where(change < 0, 4, 5))))
    risk = _reduce(fn.cross_entropy(out.risk_logits, risk_label, reduction="none"), valid, w)
    logit = out.conditional_logits
    log_cond = torch.cat([logit[:, :2].log_softmax(-1), logit[:, 2:].log_softmax(-1)], 1)
    transition = _reduce(-log_cond.gather(1, event[:, None]).squeeze(1), valid, w)
    pairs = ((out.gained, g), (out.lost, l), (out.delta_tp, change), (out.delta_fp, d))
    count_loss = sum(_huber(x, y, valid, w) for x, y in pairs) / 4
    return VOILoss(risk + transition + count_loss, risk, transition,
                   count_loss, event.masked_fill(~valid, -1))


@torch.no_grad()
def event_means(event: Tensor, marginal_df1: Tensor, weight: Tensor) -> Tensor:
    """训练范围内一次生成并冻结 [6]。输入均 [B]，event 取 VOILoss.event。

    marginal_df1 是对应物种×工况组内仅替换该件前后的组 F1 差，使用折外配对
    计数重算，严禁读外测结果。weight 可按物种等权给出。空类回退至训练侧加权
    总体均值。此量是固定其它样本时的边际估计，多件补测后的总 F1 需重新评分。
    """
    if (event.ndim != 1 or event.dtype != torch.long or event.shape != marginal_df1.shape
            or ((event < -1) | (event > 5)).any()):
        raise ValueError("need 6 event codes or -1 for an invalid row")
    valid = event >= 0
    y = _target(marginal_df1, valid, marginal_df1.double())
    w = _weights(weight, y).masked_fill(~valid, 0.)
    if not w.sum() > 0 or (y.abs() > 1).any():
        raise ValueError("need positive training mass and valid F1 differences")
    groups = (event[:, None] == torch.arange(6, device=event.device)).to(w.dtype)
    mass = groups.T @ w
    total_mean = (w @ y) / w.sum()
    safe_mass = torch.where(mass > 0., mass, torch.ones_like(mass))
    return torch.where(mass > 0., (groups.T @ (w * y)) / safe_mass, total_mean)
