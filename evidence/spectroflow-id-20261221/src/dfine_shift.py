"""D-FINE-inspired one-step residual distribution for Raman ADD.

This is an adapted discrete location head, not a DETR implementation. Training
labels come only from role-legal, supported reference windows. Inference uses
posterior mass and *rendered* full-axis detections, never reference peaks.
Coordinates and residuals are in cm^-1, not array indices.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping
import numpy as np
from scipy.special import logsumexp

BINS = np.arange(-16., 17., 2.)
BINS.setflags(write=False)
NULL = len(BINS)
N_CLASSES = NULL + 1
STEPS = tuple(range(-8, 9, 2))


@dataclass(frozen=True)
class Target:
    """mode is 'unknown', 'empty', 'unique', or 'set' (no forced direction)."""
    mode: str
    weights: tuple


def make_target(residuals, *, supported: bool) -> Target:
    """Encode *unmatched* reference offsets in the fully observed ±16 window.

    Pass supported=False for partial support, unresolved attribution across
    families, or invalid templates. Out-of-window labels must be filtered by the
    caller. Only fully observed windows with no residual get explicit null.
    """
    w = np.zeros(N_CLASSES)
    if not supported:
        return Target("unknown", tuple(w))
    d = np.asarray(residuals, dtype=float)
    if d.ndim != 1 or not np.isfinite(d).all() or np.any(np.abs(d) > 16):
        raise ValueError("supply one finite vector of residuals in [-16,16]")
    if not d.size:
        w[NULL] = 1.
        return Target("empty", tuple(w))
    for u in (d + 16.) / 2.:
        i = int(u)
        w[i] += 1 - (u - i)
        if i < NULL - 1:
            w[i+1] += u - i
    if d.size > 1:
        return Target("set", tuple((w > 0.).astype(float)))
    return Target("unique", tuple(w))


def _encode(targets, weights):
    if not len(targets):
        raise ValueError("pass a nonempty batch")
    y = np.asarray([t.weights for t in targets], dtype=float)
    if y.shape != (len(targets), N_CLASSES) or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("bad shift labels")
    partial = np.array([t.mode == "set" for t in targets])
    valid = np.array([t.mode != "unknown" for t in targets])
    if not np.allclose(y[valid & ~partial].sum(1), 1.) or np.any(y[partial].sum(1) == 0):
        raise ValueError("invalid location mass")
    a = np.ones(len(targets)) if weights is None else np.asarray(weights, dtype=float)
    if a.shape != (len(targets),) or (a < 0).any() or not np.isfinite(a).all():
        raise ValueError("invalid per-label weights")
    a = a * valid
    return y, partial, a / a.sum() if a.sum() else a


def shift_loss_grad(logits, targets, weights=None):
    """Stable mean NLL and exact dL/dlogits. Use identity/role weights if needed."""
    y, partial, a = _encode(targets, weights)
    x = np.asarray(logits, dtype=float)
    if x.shape != y.shape or not np.isfinite(x).all():
        raise ValueError("logits must be finite [batch,18]")
    lp = x - logsumexp(x, axis=1, keepdims=True)
    loss = -(y * lp).sum(1)
    grad = np.exp(lp) - y
    if partial.any():
        lp_set = np.where(y[partial] > 0, lp[partial], -np.inf)
        ln = logsumexp(lp_set, axis=1, keepdims=True)
        loss[partial] = -ln[:, 0]
        grad[partial] = np.exp(lp[partial]) - np.exp(lp_set - ln)
    return float(a @ loss), grad * a[:, None]


def make_head(feature_dim: int, width: int = 32):
    """Optional PyTorch residual head for the shared peak-family encoder."""
    import torch.nn as nn
    return nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, width),
                         nn.GELU(), nn.Linear(width, N_CLASSES))


def torch_shift_loss(logits, targets, weights=None):
    """Autograd version with the same partial-label likelihood as shift_loss_grad."""
    import torch
    y, partial, a = _encode(targets, weights)
    if tuple(logits.shape) != y.shape:
        raise ValueError("expected [batch,18]")
    lp = torch.log_softmax(logits, dim=-1)
    y_t = lp.new_tensor(y)
    partial_t = torch.as_tensor(partial, device=lp.device)
    base = -(y_t * lp).sum(-1)
    # Nonpartial rows use full support here to avoid all -inf gradients.
    lp_set = lp.masked_fill(partial_t[:, None] & (y_t <= 0), -torch.inf)
    loss = torch.where(partial_t, -torch.logsumexp(lp_set, dim=-1), base)
    return (lp.new_tensor(a) * loss).sum()


def validate_posterior(probs):
    p = np.asarray(probs, dtype=float)
    if (p.shape != (N_CLASSES,) or not np.isfinite(p).all() or np.any(p < 0)
            or abs(float(p.sum()) - 1.) > 1.e-5):
        raise ValueError("supply 18 normalized probabilities including null")
    return p / p.sum()


@dataclass(frozen=True)
class Shift:
    step: int
    p_outside: float
    direction_confidence: float
    expected_hit_gain: float
    expected_mae_drop: float
    reason: str


def choose_shift(center: float, detections: Mapping[int, float], probs, *,
                 outside_min: float = .55, direction_min: float = .75,
                 hit_margin: float = 0., mae_margin: float = 0.) -> Shift:
    """Select one legal step or zero. Thresholds are training-only search starts.

    detections[d] is the full-axis *new* peak of a legal render at center+d.
    Location gain is conditional on a non-null target; hit gain is unconditional.
    These are local diagnostics. Official TP and MAE require re-matching the
    entire selected spectrum on the scoring side. No improvement is assumed.
    """
    if not np.isfinite(center) or not 180 <= center <= 1428 or 0 not in detections:
        raise ValueError("need a legal unshifted reference rendering")
    if not (0 <= outside_min <= 1 and .5 <= direction_min <= 1
            and 0 <= hit_margin <= 1 and np.isfinite(mae_margin) and mae_margin >= 0):
        raise ValueError("invalid gating options")
    for d, observed in detections.items():
        if (d not in STEPS or not 180 <= center+d <= 1428 or not 180 <= observed <= 1428
                or abs(observed-center-d) > 8.):
            raise ValueError("invalid shift or detected coordinate")
    if probs is None:
        return Shift(0, 0., 0., 0., 0., "template")
    p = validate_posterior(probs)[:NULL]
    left, right = float(p[BINS < -8].sum()), float(p[BINS > 8].sum())
    out = left + right
    confidence = max(left, right) / out if out else 0.
    if out <= 0 or out < outside_min:
        return Shift(0, out, confidence, 0., 0., "outside_mass")
    if left == right or confidence < direction_min:
        return Shift(0, out, confidence, 0., 0., "direction")
    def hit(d):
        return float(p @ (np.abs(BINS + center - detections[d]) <= 8.))
    def mae(d):
        return float(p @ np.abs(BINS - d) / p.sum())
    base_hit, base_mae = hit(0), mae(0)
    choices = []
    for d in detections:
        if d * (right-left) <= 0:
            continue
        gain, drop = hit(d)-base_hit, base_mae-mae(d)
        if gain > hit_margin + 1.e-12 and drop > mae_margin + 1.e-12:
            choices.append((gain, drop, -abs(d), int(d)))
    if not choices:
        return Shift(0, out, confidence, 0., 0., "geometry_or_risk")
    gain, drop, _, step = max(choices)
    return Shift(step, out, confidence, gain, drop, "accepted")
