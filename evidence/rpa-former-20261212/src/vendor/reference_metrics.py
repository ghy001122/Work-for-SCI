"""Evaluation on observed Raman coordinates, followed by equal-material averaging."""

from bisect import bisect_left, insort
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks


SCORE_FIELDS = (
    "rmse", "mae", "pearson_r", "peak_precision", "peak_recall", "peak_f1",
    "peak_position_mae_cm",
)
COUNT_FIELDS = ("n_valid", "n_true_peaks", "n_pred_peaks", "n_matched_peaks")


def _peak_centres(signal, grid, prominence, min_distance_cm):
    """Local maxima inside one valid segment. Enforce separation in cm^-1."""
    peaks, _ = find_peaks(signal, prominence=prominence)
    # Highest peak wins a close pair. Stable ordering breaks equal-height ties
    # in favour of the smaller coordinate on the ascending grid.
    order = np.argsort(-signal[peaks], kind="stable")
    selected = []
    for peak in peaks[order]:
        centre = float(grid[peak])
        index = bisect_left(selected, centre)
        if index and centre - selected[index - 1] < min_distance_cm:
            continue
        if index < len(selected) and selected[index] - centre < min_distance_cm:
            continue
        insort(selected, centre)
    return np.asarray(selected)


def _match_offsets(true_centres, pred_centres, tolerance_cm):
    """Maximize number of admissible matches, then minimize absolute error."""
    if not len(true_centres) or not len(pred_centres):
        return []
    distances = np.abs(true_centres[:, None] - pred_centres)
    allowed = distances <= tolerance_cm
    # Each admissible cost is <= 1. A single forbidden edge costs more
    # than the sum of all possible admissible costs in any assignment.
    penalty = min(distances.shape) + 1
    costs = np.full(distances.shape, float(penalty))
    costs[allowed] = distances[allowed] / max(tolerance_cm, 1.0)
    rows, cols = linear_sum_assignment(costs)
    matched = allowed[rows, cols]
    return distances[rows[matched], cols[matched]].tolist()


def spectrum_metrics(y_true, y_pred, grid, mask, *, prominence,
                     min_distance_cm, tolerance_cm):
    """Score one spectrum using a common intensity scale for truth and prediction.

    All arrays are 1D on the same strictly ascending Raman grid in cm^-1.
    The Boolean mask is fixed from data coverage before scoring a prediction.
    Masked-out intensities may be NaN. Each retained point is weighted equally.
    Report undefined correlations, peak rates and unmatched peak offsets as None.
    """
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    grid = np.asarray(grid, dtype=float)
    valid = np.asarray(mask)
    if truth.ndim != 1 or any(a.shape != truth.shape for a in (pred, grid, valid)):
        raise ValueError("Expected four 1D arrays with identical shapes")
    if valid.dtype != np.bool_ or not valid.any():
        raise ValueError("A Boolean coverage mask with at least one valid point is required")
    if not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError("Expected finite, strictly increasing Raman coordinates")
    if not np.isfinite(truth[valid]).all() or not np.isfinite(pred[valid]).all():
        raise ValueError("Non-finite observation or prediction inside the evaluation mask")
    settings = np.asarray([prominence, min_distance_cm, tolerance_cm], dtype=float)
    if not np.isfinite(settings).all() or np.any(settings < 0):
        raise ValueError("Peak settings must be finite and nonnegative")

    obs, est = truth[valid], pred[valid]
    errors = est - obs
    corr = None
    if np.ptp(obs) > 0 and np.ptp(est) > 0:
        corr = float(np.corrcoef(obs, est)[0, 1])

    n_true = n_pred = 0
    offsets = []
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in boundaries.reshape(-1, 2):
        axis = grid[start:stop]
        true_centres = _peak_centres(truth[start:stop], axis, prominence, min_distance_cm)
        pred_centres = _peak_centres(pred[start:stop], axis, prominence, min_distance_cm)
        n_true += len(true_centres)
        n_pred += len(pred_centres)
        offsets.extend(_match_offsets(true_centres, pred_centres, tolerance_cm))

    matched = len(offsets)
    return {
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mae": float(np.mean(np.abs(errors))),
        "pearson_r": corr,
        "peak_precision": matched / n_pred if n_pred else None,
        "peak_recall": matched / n_true if n_true else None,
        "peak_f1": 2 * matched / (n_true + n_pred) if n_true + n_pred else None,
        "peak_position_mae_cm": float(np.mean(offsets)) if matched else None,
        "n_valid": int(valid.sum()),
        "n_true_peaks": n_true,
        "n_pred_peaks": n_pred,
        "n_matched_peaks": matched,
    }


def _summarize_scores(rows):
    result = {}
    for field in SCORE_FIELDS:
        values = [row[field] for row in rows if row[field] is not None]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {field} passed to material aggregation")
        result[field] = float(np.mean(values)) if values else None
        result["n_defined_" + field] = len(values)
    return result


def aggregate_materials(records, group_key="material_id"):
    """Average records within materials, then weight each material equally.

    For a particular score, None is omitted at each level and n_defined_*
    reports the denominator. Peak/point counts are descriptive totals.
    """
    groups = defaultdict(list)
    for row in records:
        key = row[group_key]
        if key is None or key == "" or isinstance(key, float) and not np.isfinite(key):
            raise ValueError("Missing material group")
        groups[key].append(row)
    if not groups:
        raise ValueError("No spectra to aggregate")
    materials = []
    for key, rows in groups.items():
        result = {group_key: key, "n_spectra": len(rows), **_summarize_scores(rows)}
        result.update({name: sum(row[name] for row in rows) for name in COUNT_FIELDS})
        materials.append(result)
    overall = {"n_materials": len(materials), **_summarize_scores(materials)}
    for key in ("n_spectra", *COUNT_FIELDS):
        overall[key] = sum(row[key] for row in materials)
    return materials, overall
