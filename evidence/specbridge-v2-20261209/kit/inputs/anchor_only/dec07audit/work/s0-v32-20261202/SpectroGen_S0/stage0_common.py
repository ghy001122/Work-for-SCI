"""Shared species-disjoint folds for Stage 0. No target measurements enter the split."""
from collections import Counter
import numpy as np


def resolve_folds(sample_id, species, fold=None):
    ids, groups = np.asarray(sample_id), np.asarray(species)
    if ids.ndim != 1 or groups.shape != ids.shape:
        raise ValueError("sample_id and species must be same-length 1D arrays")
    if ids.dtype.kind not in "US" or groups.dtype.kind not in "US":
        raise ValueError("IDs and species must be string arrays")
    ids, groups = ids.astype(str), groups.astype(str)
    if any(not name.strip() for name in [*ids, *groups]) or len(set(ids)) != len(ids):
        raise ValueError("IDs must be unique and all identifiers nonempty")
    counts = Counter(groups)
    if len(counts) < 4:
        raise ValueError("At least four species required")
    if fold is None:
        # Counts and names are frozen before reading any spectra. Tie-break by number of species.
        load = np.zeros(4, dtype=int)
        kinds = np.zeros(4, dtype=int)
        mapping = {}
        for name in sorted(counts, key=lambda s: (-counts[s], s)):
            idx = min(range(4), key=lambda i: (load[i], kinds[i], i))
            mapping[name] = idx
            load[idx] += counts[name]
            kinds[idx] += 1
        return np.array([mapping[g] for g in groups], dtype=int)
    folds = np.asarray(fold)
    if folds.dtype.kind not in 'iu' or folds.shape != ids.shape or set(folds.tolist()) != set(range(4)):
        raise ValueError("fold must be an integer per sample, with labels 0,1,2,3")
    if any(len(set(folds[groups == name])) != 1 for name in counts):
        raise ValueError("A species occurs in more than one fold")
    return folds.astype(int, copy=False)
