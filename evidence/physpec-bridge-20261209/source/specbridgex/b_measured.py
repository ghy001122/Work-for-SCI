"""Fold-local IR retrieval and fixed donor rendering for the shared shift model."""

import importlib
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks, peak_widths
import torch
from torch import nn
from torch.nn import functional as F

from specbridgex.b_crd import IR_AXIS, RAMAN_AXIS
from specbridgex.shared import DualIREncoder, ShiftKernelHead, make_transfer


MAX_PEAKS = 32


def normalize_visible(signal, mask):
    signal, mask = np.asarray(signal), np.asarray(mask, dtype=bool)
    if signal.shape != mask.shape:
        raise ValueError("IR and visible mask must align")
    low = np.where(mask, signal, np.inf).min(axis=-1, keepdims=True)
    high = np.where(mask, signal, -np.inf).max(axis=-1, keepdims=True)
    low = np.where(np.isfinite(low), low, 0)
    span = np.maximum(high - low, 1e-12)
    return np.where(mask, (np.where(mask, signal, low) - low) / span, 0).astype(np.float32)


def visible_spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


class MeasuredData:
    def __init__(self, bundle, *, raw_required):
        self.bundle = Path(bundle)
        kit = self.bundle / "dec07audit/work/s0-v32-20261202/SpectroGen_S0"
        self.source = kit / "train_with_source_params.npz"
        with np.load(self.source, allow_pickle=False) as data:
            self.ids = data["sample_id"].astype(str)
            self.species = data["species"].astype(str)
            self.folds = data["fold"]
            self.mask = data["ir_mask"].astype(bool)
            self.ir = data["ir"].astype(np.float32)
            if not (np.array_equal(data["ir_axis"], IR_AXIS) and np.array_equal(data["raman_axis"], RAMAN_AXIS)
                    and (data["split"] == "train").all()):
                raise ValueError("The measured B lane must use the frozen train-only axes")
        if len(self.ids) != 160 or len(set(self.ids)) != len(self.ids) or len(set(self.species)) != 88:
            raise ValueError("Expected 160 specimens from the frozen 88 species")
        for species in set(self.species):
            if len(set(self.folds[self.species == species])) != 1:
                raise ValueError(f"Species crosses the frozen outer-fold boundary: {species}")
        raw = self.bundle / "raw_train_ir.npz"
        self.raw_source = str(raw if raw.is_file() else self.source)
        if raw.is_file():
            with np.load(raw, allow_pickle=False) as data:
                axis_key = "ir_axis"
                if not (np.array_equal(data["sample_id"].astype(str), self.ids)
                        and np.array_equal(data[axis_key], IR_AXIS)
                        and np.array_equal(data["ir_mask"], self.mask)):
                    raise ValueError("Raw IR identity, native masks or coordinates disagree with the frozen roster")
                self.raw = data["ir"].astype(np.float32)
        elif raw_required:
            raise FileNotFoundError(f"Measured reveal-and-renormalize requires native intensity export {raw}")
        else:
            self.raw = self.ir
        if not np.isfinite(self.raw[self.mask]).all():
            raise ValueError("Raw IR has a non-finite observed value")
        ypath = self.bundle / "raman_train.npy"
        mpath = self.bundle / "raman_mask_train.npy"
        self._y = np.load(ypath, mmap_mode="r", allow_pickle=False) if ypath.is_file() else None
        self._ymask = np.load(mpath, mmap_mode="r", allow_pickle=False) if mpath.is_file() else None
        if self._y is not None and self._y.shape != (len(self.ids), len(RAMAN_AXIS)):
            raise ValueError(f"Shape mismatch in {ypath}")
        if self._ymask is not None and self._ymask.shape != (len(self.ids), len(RAMAN_AXIS)):
            raise ValueError(f"Shape mismatch in {mpath}")
        sys.path.insert(0, str(kit))
        try:
            self.evaluate_spectrum = importlib.import_module("reference_metrics").spectrum_metrics
        finally:
            sys.path.remove(str(kit))

    def truth(self, indices):
        if self._y is not None and self._ymask is not None:
            return self._y[indices], self._ymask[indices].astype(bool)
        with np.load(self.source, allow_pickle=False) as data:
            return data["raman"][indices], data["raman_mask"][indices].astype(bool)

    def score(self, truth, mask, pred):
        return self.evaluate_spectrum(truth, pred, RAMAN_AXIS, mask, prominence=0.10,
                                      min_distance_cm=8.0, tolerance_cm=8.0)


def peak_bank(signal, mask):
    """Prominence components on native intervals; the remainder stays fixed."""
    scored = []
    for lo, hi in visible_spans(mask):
        peaks, properties = find_peaks(signal[lo:hi], prominence=0.10, distance=4)
        if not len(peaks):
            continue
        widths = peak_widths(signal[lo:hi], peaks, rel_height=0.5)[0]
        for peak, prominence, width in zip(peaks, properties["prominences"], widths):
            scored.append((float(prominence), lo + int(peak), max(1.0, float(width) / 2.35482), lo, hi))
    scored = sorted(sorted(scored, key=lambda row: (-row[0], row[1]))[:MAX_PEAKS], key=lambda row: row[1])
    components = np.zeros((MAX_PEAKS, len(signal)), dtype=np.float32)
    centers = np.full(MAX_PEAKS, RAMAN_AXIS[0], dtype=np.float32)
    valid = np.zeros(MAX_PEAKS, dtype=bool)
    for j, (prominence, peak, sigma, lo, hi) in enumerate(scored):
        centers[j] = RAMAN_AXIS[peak]
        valid[j] = True
        coordinate = np.arange(lo, hi)
        components[j, lo:hi] = prominence * np.exp(-0.5 * ((coordinate - peak) / sigma) ** 2)
    source = np.where(mask, np.maximum(signal, 0), 0).astype(np.float32)
    summed = components.sum(axis=0)
    components *= np.minimum(1, source / np.maximum(summed, 1e-12))
    remainder = np.maximum(source - components.sum(axis=0), 0)
    shifted = np.tile(np.arange(len(signal), dtype=np.int64), (9, 1))
    for lo, hi in visible_spans(mask):
        shifted[:, lo:hi] = np.clip(np.arange(lo, hi)[None, :] + np.arange(-4, 5)[:, None], lo, hi - 1)
    return components, remainder, centers, valid, shifted


class FoldLibrary:
    def __init__(self, data, indices, device, bands=8):
        self.indices = np.asarray(indices)
        self.ids = data.ids[indices]
        self.species = data.species[indices]
        self.raw = np.where(data.mask[indices], data.raw[indices], 0)
        self.mask = data.mask[indices]
        self.ir = normalize_visible(self.raw, self.mask)
        self.y, self.ymask = data.truth(indices)
        components, residual, centers, peaks, shift = zip(*(peak_bank(row, mask) for row, mask in zip(self.y, self.ymask)))
        tensors = (components, residual, centers, peaks, shift, self.ir, self.mask)
        (self.components, self.residual, self.centers, self.peaks, self.shift_index,
         self.ir_tensor, self.mask_tensor) = [torch.as_tensor(np.asarray(x), device=device) for x in tensors]
        self.device = device
        self.bands = bands
        self.token_cache = None

    def find_donors(self, q_ir, q_mask, q_species):
        """Compare two scaled signals after normalization on their common support."""
        q_ir = np.where(q_mask, q_ir, 0)
        common = self.mask[None] & q_mask[:, None]
        counts = common.sum(axis=-1)
        lhs = normalize_visible(np.broadcast_to(q_ir[:, None, :], common.shape), common)
        rhs = normalize_visible(np.broadcast_to(self.raw[None], common.shape), common)
        distance = np.sqrt(((lhs - rhs)**2).sum(axis=-1) / np.maximum(counts, 1))
        valid = ((counts >= np.maximum(8, (q_mask.sum(axis=-1) * 0.5))[:, None])
                 & (q_species[:, None] != self.species[None]))
        distance = np.where(valid, distance, np.inf)
        # Stable ties inherit the original frozen roster order.
        rank = np.argsort(distance, axis=-1, kind="stable")
        selected = rank[:, 0]
        minimum = distance[np.arange(len(selected)), selected]
        no_donor = ~np.isfinite(minimum)
        donor_gap, spread = np.zeros(len(selected)), np.zeros(len(selected))
        for i, top in enumerate(rank[:, :3]):
            top = top[np.isfinite(distance[i, top])]
            if len(top) >= 2:
                donor_gap[i] = distance[i, top[1]] - distance[i, top[0]]
                pair_support = self.ymask[top[0]] & self.ymask[top[1]]
                if pair_support.any():
                    spread[i] = np.sqrt(np.mean((self.y[top[0], pair_support] - self.y[top[1], pair_support])**2))
        return selected, no_donor, np.nan_to_num(minimum, posinf=1), donor_gap, spread

    def registration_targets(self, y, masks, donor):
        labels = np.zeros((len(donor), MAX_PEAKS), dtype=np.float32)
        eligible = np.zeros((len(donor), MAX_PEAKS), dtype=bool)
        for i, (source, signal, mask) in enumerate(zip(donor, y, masks)):
            _, _, centers, true_peaks, _ = peak_bank(signal, mask)
            donor_peaks = self.peaks[source].cpu().numpy()
            reference = self.centers[source].cpu().numpy()[donor_peaks]
            query = centers[true_peaks]
            if not len(reference) or not len(query):
                continue
            offset = query[None, :] - reference[:, None]
            valid = np.abs(offset) <= 8
            cost = np.where(valid, np.abs(offset) / 8, min(offset.shape) + 1)
            j, k = linear_sum_assignment(cost)
            keep = valid[j, k]
            offset_indices = np.flatnonzero(donor_peaks)[j[keep]]
            labels[i, offset_indices] = offset[j[keep], k[keep]]
            eligible[i, offset_indices] = True
        return labels, eligible


class PhysicalShift(nn.Module):
    def __init__(self):
        super().__init__()
        self.transfer = make_transfer()
        # Explicit contracts also guard accidental divergent types in downstream classes.
        if type(self.transfer["encoder"]) is not DualIREncoder or type(self.transfer["shift_head"]) is not ShiftKernelHead:
            raise TypeError("Physics and flagship must share the exact SpecBridge-X shift classes")

    def conditional(self, q, qm, r, rm, centers, peaks, *, mode):
        encoder, readout = self.transfer["encoder"], self.transfer["shift_head"]
        n = len(q)
        tokens = encoder(torch.cat((q, r), dim=0), torch.cat((qm, rm), dim=0))
        qtokens = type(tokens)(tokens.tokens[:n], tokens.valid[:n], tokens.centers_cm)
        rtokens = type(tokens)(tokens.tokens[n:], tokens.valid[n:], tokens.centers_cm)
        return readout(readout.peak_features(qtokens, rtokens, centers, peaks), peaks, mode=mode)

    def forward(self, q, qm, library, donor, no_donor, *, mode):
        if torch.is_inference_mode_enabled() and not self.training:
            encoder, readout = self.transfer["encoder"], self.transfer["shift_head"]
            if library.token_cache is None or library.token_cache[0] is not self:
                library.token_cache = (self, encoder(library.ir_tensor, library.mask_tensor))
            frozen = library.token_cache[1]
            reference = type(frozen)(frozen.tokens[donor], frozen.valid[donor], frozen.centers_cm)
            query = encoder(q, qm)
            features = readout.peak_features(query, reference, library.centers[donor], library.peaks[donor])
            kernel, centers = readout(features, library.peaks[donor], mode=mode)
        else:
            kernel, centers = self.conditional(q, qm, library.ir_tensor[donor], library.mask_tensor[donor],
                                               library.centers[donor], library.peaks[donor], mode=mode)
        shifted = torch.einsum("bjk,bjl->bkl", kernel, library.components[donor])
        moved = torch.zeros_like(shifted).scatter_add_(2, library.shift_index[donor], shifted).sum(dim=1)
        pred = (library.residual[donor] + moved).masked_fill(no_donor[:, None], 0)
        return pred, centers.masked_fill(no_donor[:, None], 0), kernel


def predict_views(model, data, library, rows, visible_inputs):
    """Inputs are already projected to the authorized visible view by the revealer."""
    spectra, metadata = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            block = slice(start, start + 16)
            q, mask = visible_inputs[0][block], visible_inputs[1][block]
            result = library.find_donors(q, mask, data.species[rows[block]])
            donor, missing, distance, margin, spread = result
            tensor = lambda array: torch.as_tensor(array, device=library.device)
            pred, _, _ = model(tensor(normalize_visible(q, mask)), tensor(mask), library, tensor(donor),
                               tensor(missing), mode="conditional")
            spectra.extend(pred.cpu().numpy())
            metadata.extend(dict(donor="" if no_donor else str(library.ids[choice]), distance=float(dist),
                                 margin=float(gap), spread=float(disagree), no_donor=bool(no_donor))
                            for choice, no_donor, dist, gap, disagree in zip(donor, missing, distance, margin, spread))
    return np.asarray(spectra, dtype=np.float32), metadata


def measured_loss(model, spectra, observed, library, donor, missing, truth, target_mask, shifts, shift_mask):
    pred, shift, _ = model(spectra, observed, library, donor, missing, mode="conditional")
    active = shift_mask & ~missing[:, None]
    peak = (F.smooth_l1_loss(shift / 8, shifts / 8, reduction="none") * active).sum() / active.sum().clamp_min(1)
    recon = ((pred - truth).square() * target_mask).sum(dim=1) / target_mask.sum(dim=1).clamp_min(1)
    return recon.mean() + peak, int(active.sum())
