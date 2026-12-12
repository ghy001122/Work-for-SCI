"""Prepare supported numerical spectra. All wavenumbers are in cm^-1."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/preprocess_config.json"


def read_spectrum(path):
    # Source headers use several legacy encodings. Numeric rows are ASCII.
    with Path(path).open("r", encoding="latin-1", newline=None) as stream:
        points = np.loadtxt(stream, delimiter=",", comments="#", ndmin=2)
    if points.shape[1] != 2:
        raise ValueError(f"Expected two numeric columns in {path}")
    points = points[np.isfinite(points).all(axis=1)]
    axis, inverse = np.unique(points[:, 0], return_inverse=True)
    if len(axis) < 2:
        raise ValueError(f"Insufficient finite coordinates in {path}")
    signal = np.bincount(inverse, weights=points[:, 1]) / np.bincount(inverse)
    return axis, signal


def support(axis, grid, gap_multiplier):
    right = np.searchsorted(axis, grid).clip(0, len(axis) - 1)
    left = (right - 1).clip(0)
    inside = (grid >= axis[0]) & (grid <= axis[-1])
    # Never interpolate across a sampling break larger than the native spacing rule.
    spacing = np.median(np.diff(axis))
    across_small_gap = (axis[right] - axis[left]) <= spacing * gap_multiplier
    return inside & (across_small_gap | (axis[right] == grid))


def grid_and_mask(axis, signal, grid, gap_multiplier, hidden_intervals=()):
    valid = support(axis, grid, gap_multiplier)
    for start, end in hidden_intervals:
        if not start <= end:
            raise ValueError("Bad hidden interval")
        # Exclude interpolation brackets touching the concealed source band as well.
        right = np.searchsorted(axis, grid).clip(0, len(axis) - 1)
        left = np.clip(right - 1, 0, len(axis) - 1)
        left = np.where(axis[right] == grid, right, left)
        valid &= ~((axis[right] >= start) & (axis[left] <= end))
    if not valid.any():
        raise ValueError("No usable data on the frozen grid")
    sampled = np.interp(grid[valid], axis, signal)
    span = np.ptp(sampled)
    scaled = np.zeros(len(grid), dtype=np.float32)
    if span > 0:
        scaled[valid] = (sampled - sampled.min()) / span
    return scaled, valid


def uniform_grid(axes, step):
    lo = min(a[0] for a in axes)
    hi = max(a[-1] for a in axes)
    return np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step


def fit_grids(ir_axes, raman_axes, config):
    step = config["step_cm"]
    xgrid = uniform_grid(ir_axes, step)
    grid = uniform_grid(raman_axes, step)
    fraction = np.mean(
        [support(a, grid, config["maximum_gap_multiplier"]) for a in raman_axes], axis=0
    )
    retained = np.flatnonzero(fraction >= config["raman_min_train_coverage"])
    if not len(retained):
        raise ValueError("No sufficiently supported Raman band in training data")
    islands = np.split(retained, np.flatnonzero(np.diff(retained) > 1) + 1)
    return xgrid, grid[max(islands, key=len)]


def read_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
