"""Fold-scoped A-line inputs and the fixed pointwise donor decomposition."""

import csv
import json
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
from scipy.signal import find_peaks, peak_widths
import torch


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


class Cohort:
    def __init__(self, bundle, seed):
        self.bundle = Path(bundle)
        root = self.bundle / "dec07audit"
        self.kit = root / "work/s0-v32-20261202/SpectroGen_S0"
        self.runs = root / "runs/autodl"
        self.assignments = self.runs / "s1-r1-seed2026-20261202/first_round/assignments.csv"
        z = read_npz(self.kit / "train_with_source_params.npz")
        self.ids, self.species, self.folds = (z[key] for key in ("sample_id", "species", "fold"))
        self.ir_axis, self.axis = (z[key] for key in ("ir_axis", "raman_axis"))
        self.ir_mask, self.mask = (z[key].astype(bool) for key in ("ir_mask", "raman_mask"))
        self.ir = np.where(self.ir_mask, z["ir"], 0.).astype("f")
        self.raman = np.where(self.mask, z["raman"], 0.).astype("f")
        if (np.any(~np.isfinite(self.ir)) or np.any(~np.isfinite(self.raman))
                or not np.array_equal(self.axis, np.arange(180, 1430, 2))
                or not np.array_equal(self.ir_axis, np.arange(374, 4002, 2))
                or len(np.unique(self.ids)) != 160 or len(np.unique(self.species)) != 88):
            raise ValueError("Unexpected frozen A-line cohort")
        if seed != 2026:
            raise ValueError("Sprint 1 flagship entry freezes seed 2026")
        self.b = self._frozen("b")
        self.bg = self._frozen("bg")
        self.codes = np.unique(self.species, return_inverse=True)[1]
        self.halves = np.full(len(self.ids), -1, dtype=int)
        known = {s: i for i, s in enumerate(self.ids)}
        with self.assignments.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                i = known[row["sample_id"]]
                if (self.folds[i] != int(row["fold"]) or self.species[i] != row["species"]
                        or self.halves[i] != -1):
                    raise ValueError("Frozen half-fold provenance changed")
                self.halves[i] = int(row["scored_half"])
        if not np.isin(self.halves, (0, 1)).all():
            raise ValueError("Incomplete frozen half-fold provenance")
        self.source_ids = self.ids.copy()
        pairs = root / "data/pairs.csv"
        if pairs.is_file():
            source = {}
            with pairs.open(encoding="utf-8-sig", newline="") as file:
                for row in csv.DictReader(file):
                    source[row["pair_id"]] = row["raman_record_id"]
            if source.keys() >= known.keys():
                self.source_ids = np.asarray([source[s] for s in self.ids])

    def _frozen(self, tag):
        z = read_npz(self.runs / f"s0-v32-seed2026-20261202-oof/{tag}_oof.npz")
        indices = {s: i for i, s in enumerate(z["sample_id"])}
        if indices.keys() != set(self.ids):
            raise ValueError(f"Wrong membership in frozen {tag}")
        ix = np.asarray([indices[s] for s in self.ids])
        if not (np.array_equal(self.species, z["species"][ix])
                and np.array_equal(self.folds, z["fold"][ix])
                and np.array_equal(self.axis, z["raman_axis"])):
            raise ValueError(f"Wrong frozen {tag} coordinates")
        if not np.isfinite(z["pred"][ix]).all():
            raise ValueError(f"Nonfinite frozen {tag} spectrum")
        return z["pred"][ix].astype("f")

    def fold(self, fold):
        train = np.flatnonzero(self.folds != fold)
        halves = tuple(np.flatnonzero((self.folds == fold) & (self.halves == h)) for h in (0, 1))
        scope = [set(self.species[k]) for k in (train, *halves)]
        if len(train) != 120 or [len(x) for x in scope] != [66, 11, 11]:
            raise ValueError("Expected frozen 120 train/40 score identity structure")
        if any(scope[a] & scope[b] for a, b in ((0,1), (0,2), (1,2))):
            raise ValueError("Cross-species fold leak")
        return train, halves

    def point_meta(self, indices):
        return dict(sample_id=self.ids[indices], species=self.species[indices], fold=self.folds[indices],
                    score_half=self.halves[indices], raman_axis=self.axis)

    def utility_input(self, ix, lib):
        species_diff = self.species[ix, None] != self.species[lib.indices][None]
        source_diff = self.source_ids[ix, None] != self.source_ids[lib.indices][None]
        return tensor(species_diff & source_diff, lib.y.device)

    def score_fn(self):
        sys.path.insert(0, str(self.kit))
        from score_s0 import score
        return score


def tensor(value, device):
    return torch.as_tensor(value, device=device)


def random_groups(data, rows, seed):
    names = np.unique(data.species[rows])
    rng = np.random.default_rng(seed)
    return tuple(rows[np.isin(data.species[rows], names)] for names in np.array_split(rng.permutation(names), 3))


def fit_provenance(data, rows):
    return json.dumps(sorted(set(data.species[rows])))


def species_batch(data, rows, seed, count=8):
    """Yield fixed independent species-balanced batches and never reuse the RNG for probes."""
    rng = np.random.default_rng(seed)
    groups = {s: rows[data.species[rows] == s] for s in np.unique(data.species[rows])}
    keys = list(groups)
    while True:
        names = rng.choice(keys, size=min(count,len(keys)), replace=False)
        yield np.asarray([rng.choice(groups[s]) for s in names])


def swap_rows(ir, mask, species):
    strength = np.sqrt(np.square(np.where(mask, ir, 0.), dtype=float).sum(1) / np.maximum(mask.sum(1), 1))
    replacement, overlaps = [], []
    for i, original in enumerate(ir):
        intersection = mask & mask[i]
        cost = (mask != mask[i]).sum(1) + np.abs(strength - strength[i])
        cost[(species == species[i]) | ~intersection.any(axis=1)] = np.inf
        j = int(np.argmin(cost))
        if not np.isfinite(cost[j]):
            j = i
        replacement.append(j)
        overlaps.append(intersection[j] if j != i else np.zeros_like(intersection[j]))
    indices, overlap = np.asarray(replacement), np.asarray(overlaps)
    return np.where(overlap, ir[indices], ir), indices, overlap


def observed_spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def measured_peaks(y, mask, prominence=.10):
    records = []
    for left, right in observed_spans(mask):
        signal = y[left:right]
        peaks, props = find_peaks(signal, prominence=prominence, distance=4)
        widths = peak_widths(signal, peaks, rel_height=.5)[0]
        for i, peak in enumerate(peaks):
            a, b = int(props["left_bases"][i]), int(props["right_bases"][i])
            records.append((left+peak, max(1., widths[i]), props["prominences"][i], left+a, left+b))
    return records


def editable(y, observed, top=32):
    """Allocate nonnegative component responsibility within the two supporting valleys."""
    records = sorted(measured_peaks(y, observed, .035), key=lambda t: (-t[2], t[0]))[:top]
    records.sort(key=lambda t: t[0])
    point = np.arange(len(y),dtype=np.int64)
    parts = np.zeros((top, len(y)), dtype="f")
    centres = np.full(top, 180., dtype="f")
    valid = np.zeros(top, dtype=bool)
    features = np.zeros((top,6), dtype="f")
    for j, (centre, width, prominence, left, right) in enumerate(records):
        support = (point >= left) & (point <= right) & observed
        parts[j] = np.exp(-.5*((point-centre)/max(1., width*.65))**2)*support
        centres[j] = 180 + 2*centre
        valid[j] = True
        features[j] = ((centre / max(len(y)-1,1)), width/20, 0, prominence,
                       max(y[centre] - y[left], 0)/max(1, centre-left),
                       max(y[centre] - y[right], 0)/max(1, right-centre))
    parts *= np.maximum(y, 0)[None, :] / np.maximum(1., parts.sum(axis=0))
    features[:,2] = 2*parts.sum(axis=1)/20
    residue = np.maximum(y - parts.sum(axis=0), 0.)
    index = np.repeat(point[None], 9, axis=0)
    for a,b in observed_spans(observed):
        index[:,a:b] = np.clip(point[None,a:b]+np.arange(-4,5)[:,None], a, b-1)
    return parts, residue, features, centres, valid, index


class Library(NamedTuple):
    indices: np.ndarray
    x: torch.Tensor
    imask: torch.Tensor
    y: torch.Tensor
    mask: torch.Tensor
    mean: torch.Tensor
    mean_mask: torch.Tensor
    parts: torch.Tensor
    residue: torch.Tensor
    features: torch.Tensor
    centres: torch.Tensor
    peaks: torch.Tensor
    shift: torch.Tensor
    padded_groups: torch.Tensor
    groups_valid: torch.Tensor


def library(data, rows, device):
    """A unique acquisition occupies one record slot, with fixed lexicographic tie order."""
    seen = set()
    indices = []
    for i in sorted(rows, key=lambda i: data.ids[i]):
        source = data.source_ids[i]
        if source not in seen:
            indices.append(i)
            seen.add(source)
    indices = np.asarray(indices, dtype=int)
    if not len(indices):
        raise ValueError("The training-side donor library is empty")
    s = data.species[indices]
    groups = [np.flatnonzero(s == name) for name in np.unique(s)]
    target, masks = data.raman[indices], data.mask[indices]
    means, avail = [], []
    for g in groups:
        counts = masks[g].sum(axis=0)
        means.append(target[g].sum(axis=0)/np.maximum(counts,1))
        avail.append(counts > 0)
    coverage = np.sum(avail, axis=0)
    mean = np.sum(means,axis=0)/np.maximum(coverage,1)
    padded = np.zeros((len(groups), max(map(len,groups))), dtype=np.int64)
    group_valid = np.zeros_like(padded, dtype=bool)
    for i,g in enumerate(groups):
        padded[i,:len(g)] = g
        group_valid[i,:len(g)] = True
    pk = tuple(map(np.stack, zip(*(editable(y,m) for y,m in zip(target,masks)))))
    values = (data.ir[indices], data.ir_mask[indices], target, masks, mean.astype("f"), coverage>0,
              *pk,padded,group_valid)
    return Library(indices, *(tensor(a, device) for a in values))
