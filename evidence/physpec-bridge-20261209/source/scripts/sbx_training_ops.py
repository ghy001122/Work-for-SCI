"""Train-time tensor operations used by the Sprint 1 A/C lanes. Requires PyTorch."""
import math
from typing import Dict, Iterable, Mapping, NamedTuple, Tuple

import torch
from torch import Tensor


class GeometryLosses(NamedTuple):
    maxavg: Tensor
    first_difference: Tensor
    windows_per_scale: Tensor
    adjacent_pairs: Tensor


def _species_average(per_sample: Tensor, present: Tensor, species: Tensor) -> Tensor:
    """Average eligible samples within species, then give eligible species equal weight."""
    _, group = torch.unique(species, return_inverse=True)
    zeros = torch.zeros_like(per_sample)
    totals = zeros.scatter_add(0, group, torch.where(present, per_sample, zeros))
    counts = zeros.scatter_add(0, group, present.to(per_sample.dtype))
    return (totals / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


def peak_geometry(
    pred: Tensor, target: Tensor, mask: Tensor, species: Tensor, spacing_cm: float = 2.0
) -> GeometryLosses:
    """Compare [N,L] spectra in FP32; mask is bool, species[N] contains integer IDs.

    Each contiguous valid run starts its own non-overlapping windows of widths
    2/4/8. Discard per-run tails and average max/average absolute errors 1:1.
    Average available scales per sample, then samples per species and species.
    Slope uses only valid adjacent point pairs. All-missing terms give
    differentiable zero. Counts describe exactly which sample/scale contributed.
    Multiply the UNWEIGHTED scalars by 0.10 and 0.05 in A, use 0.10*maxavg in C.
    """
    if pred.ndim != 2 or pred.shape != target.shape or pred.shape != mask.shape:
        raise ValueError("pred, target, mask must have matching [N,L] shapes")
    n, length = pred.shape
    if n == 0 or length == 0 or species.shape != (n,) or mask.dtype != torch.bool:
        raise ValueError("need nonempty [N,L], a bool mask and species[N]")
    if spacing_cm <= 0 or not math.isfinite(spacing_cm):
        raise ValueError("spacing_cm must be finite and positive")
    if torch.is_floating_point(species) or species.dtype == torch.bool or torch.is_complex(species):
        raise TypeError("species must contain integer identity codes")

    species = species.to(pred.device)
    values = pred.float().masked_fill(~mask, 0.0)
    truth = target.detach().float().masked_fill(~mask, 0.0)
    index = torch.arange(length, device=pred.device).expand(n, length)
    preceding = torch.cat((torch.zeros_like(mask[:, :1]), mask[:, :-1]), dim=1)
    run_start = torch.where(mask & ~preceding, index, torch.zeros_like(index)).cummax(dim=1).values
    offset = index - run_start
    means, counts = [], []
    for width in (2, 4, 8):
        if length < width:
            means.append(values.sum(dim=1) * 0.0)
            counts.append(torch.zeros(n, dtype=torch.long, device=pred.device))
            continue
        # Unfold gives views. Choose complete windows aligned to the true run start.
        ok = mask.unfold(1, width, 1).all(dim=-1) & (offset[:, :length-width+1] % width == 0)
        p = values.unfold(1, width, 1)
        t = truth.unfold(1, width, 1)
        peak_error = (p.amax(dim=-1) - t.amax(dim=-1)).abs()
        avg_error = (p.mean(dim=-1) - t.mean(dim=-1)).abs()
        err = (0.5 * (peak_error + avg_error)).masked_fill(~ok, 0.0)
        count = ok.sum(dim=1)
        counts.append(count)
        means.append(err.sum(dim=1) / count.clamp_min(1))
    window_counts = torch.stack(counts, dim=1)
    valid_scales = (window_counts > 0).sum(dim=1)
    peak_per_sample = torch.stack(means, dim=1).sum(dim=1) / valid_scales.clamp_min(1)

    pair_mask = mask[:, 1:] & mask[:, :-1]
    pairs = pair_mask.sum(dim=1)
    residual = values - truth
    slope_error = (residual[:, 1:] - residual[:, :-1]).abs() / spacing_cm
    slope_per_sample = slope_error.masked_fill(~pair_mask, 0.0).sum(dim=1) / pairs.clamp_min(1)
    return GeometryLosses(
        _species_average(peak_per_sample, valid_scales > 0, species),
        _species_average(slope_per_sample, pairs > 0, species),
        window_counts, pairs,
    )


def shared_grad_norms(
    weighted_terms: Mapping[str, Tensor], parameters: Iterable[Tensor], reference: str = "mse"
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Return L2 norms and ratios for already weighted scalars on the SAME shared parameters.

    Call on a single FP32 forward with autocast disabled, before loss scaling,
    clipping or backward. Missing graph paths contribute zero. Does not write
    .grad or consume the graph used for the actual update. Requires a nonzero,
    finite reference; report both actual ratios and hinge/negative eligibility.
    """
    params = tuple(p for p in parameters if p.requires_grad)
    if not params or reference not in weighted_terms:
        raise ValueError("need trainable shared parameters and the reference term")
    if any(p.dtype != torch.float32 or p.device != params[0].device for p in params):
        raise ValueError("run the diagnostic on same-device FP32 master parameters")
    names, norms = [], []
    for name, term in weighted_terms.items():
        if term.ndim or term.device != params[0].device or term.dtype != torch.float32:
            raise ValueError("each weighted term must be an FP32 scalar on the shared device")
        square = params[0].new_zeros(())
        if term.requires_grad:
            gradients = torch.autograd.grad(
                term, params, retain_graph=True, create_graph=False, allow_unused=True
            )
            for gradient in gradients:
                if gradient is not None:
                    square = square + gradient.detach().float().square().sum()
        names.append(name)
        norms.append(square.sqrt())
    values = dict(zip(names, torch.stack(norms).cpu().tolist()))
    if any(not math.isfinite(v) for v in values.values()) or values[reference] <= 0.0:
        raise ValueError("nonfinite gradient or zero reference norm: {}".format(values))
    return values, {name: v / values[reference] for name, v in values.items()}


def phys_lr_factor(step: int, total_steps: int = 750, warmup_steps: int = 50) -> float:
    """Multiplier for *new* PhysEvo/Pure1D parameters at 1-based optimizer update step.

    Set that group's lr to 5e-4 * factor before optimizer.step(). The first
    update uses 1/50, update 50 uses 1, and the last scheduled update uses 0.
    The optional unfrozen original matrices of PhysEvo keep their constant lr.
    """
    if not 1 <= warmup_steps < total_steps or not 1 <= step <= total_steps:
        raise ValueError("require 1 <= step <= total_steps and 1 <= warmup_steps < total_steps")
    if step <= warmup_steps:
        return step / warmup_steps
    phase = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * phase))


def add_lmm_flag(parser):
    """None means use the YAML value. A CLI flag only enables LMM on a new run."""
    parser.add_argument("--lmm-mixup", action="store_true", default=None,
                        help="Enable compatible linear mixture pairs during 66-species training")


def lmm_pairs(x, y, mx, my, *, pairs, compatible, arm, stage, enabled,
              rng, probability=0.25, alpha=0.4):
    """Optional extra supervision for preselected ordinary training pairs.

    x[N,I], y[N,L] are comparable visible-domain intensities, mx/my are bool.
    pairs[P,2] index DISTINCT training specimens. The caller builds the pairs
    inside the current allowed training partition, by provenance, instrument and
    intensity convention. compatible[P] is the resulting physical eligibility.
    rng is a seeded NumPy Generator. With probability p per minibatch, return
    (x_mix,y_mix,mx_mix,my_mix,lambda[P],pair_indices[P,2]); otherwise None.
    Use this extra view for spectrum/geometry supervision only. Keep the real
    batch for retrieval, contrastive and event losses; preserve optimizer steps.
    """
    if not enabled:
        return None
    if arm not in ("F3", "F4", "pure1d") or stage != "train66":
        raise ValueError("Mixup is restricted to F3/F4/Pure1D train66 partitions")
    if not 0.0 <= probability <= 1.0 or not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("Invalid LMM probability or beta shape")
    if rng.random() >= probability:
        return None
    if x.ndim != 2 or y.ndim != 2 or x.size(0) != y.size(0):
        raise ValueError("Expected aligned [N,I] IR, [N,L] Raman")
    if x.shape != mx.shape or y.shape != my.shape or mx.dtype != torch.bool or my.dtype != torch.bool:
        raise ValueError("LMM requires both native boolean observation masks")
    pairs = torch.as_tensor(pairs, device=x.device)
    compatible = torch.as_tensor(compatible, device=x.device)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long:
        raise ValueError("LMM requires integer pair indices [P,2]")
    if compatible.shape != pairs.shape[:1] or compatible.dtype != torch.bool:
        raise ValueError("LMM requires a physical compatibility mask [P]")
    pairs = pairs[compatible]
    if not pairs.numel():
        return None
    if torch.any(pairs < 0) or torch.any(pairs >= x.size(0)) or torch.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("LMM pairs must be distinct in-partition records")
    i, j = pairs.unbind(1)
    mask_x, mask_y = mx[i] & mx[j], my[i] & my[j]
    good = mask_x.any(1) & mask_y.any(1)
    pairs, mask_x, mask_y = pairs[good], mask_x[good], mask_y[good]
    if not pairs.numel():
        return None
    i, j = pairs.unbind(1)
    lam = torch.as_tensor(rng.beta(alpha, alpha, size=len(pairs)), device=x.device, dtype=torch.float32)
    weight = lam[:, None]
    def blend(value, mask):
        left = value[i].float().masked_fill(~mask, 0.0)
        right = value[j].float().masked_fill(~mask, 0.0)
        return weight * left + (1.0 - weight) * right
    return blend(x, mask_x), blend(y.detach(), mask_y), mask_x, mask_y, lam, pairs
