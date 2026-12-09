"""Frequency-only CRD cases, nuisance-marginalized information, and window risk."""

import csv
import importlib
import json
import os
from pathlib import Path
import re
import sys
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve


IR_AXIS = np.arange(374, 4002, 2, dtype=float)
RAMAN_AXIS = np.arange(180, 1430, 2, dtype=float)
PREFIX_BYTES = 4 * 1024**2
DELTA = 0.005
NOISE = 0.002
SIGMA_CM = 8.0
HISTORICAL = IR_AXIS <= 1400
NUISANCE_UNITS = (0.01, 0.01, 0.03, 1.0, 1.0)


@dataclass
class Case:
    source_record: str
    identity: str
    formula: str
    family: str
    reference: np.ndarray
    endpoints: np.ndarray
    mode_ids: np.ndarray
    centers: np.ndarray
    endpoint_centers: np.ndarray
    mode_jacobian: np.ndarray
    ir_jacobian: np.ndarray
    raman_jacobian: np.ndarray
    nuisance: np.ndarray
    endpoint_nuisance: np.ndarray
    historical_rank: int
    historical_invisible: float
    analytic_fd_max_error: float


def effective_info(V, Z, Sigma, precision_eta, observed):
    """Information in observed rows; diagonal sensor covariance uses Woodbury."""
    visible = np.asarray(observed, dtype=bool)
    x = np.asarray(V, dtype=float)[visible]
    noise = np.asarray(Sigma, dtype=float)
    if not visible.any():
        return np.zeros((V.shape[1], V.shape[1]), dtype=float)
    if Z is None:
        z = np.empty((len(x), 0))
    else:
        z = np.asarray(Z, dtype=float)[visible]
    if noise.ndim <= 1:
        sd = np.sqrt(noise if noise.ndim == 0 else noise[visible])
        vx, zx = x / sd.reshape(-1, 1), z / sd.reshape(-1, 1)
        result = vx.T @ vx
        if z.shape[1]:
            precision = np.asarray(precision_eta, dtype=float)
            precision = np.diag(precision) if precision.ndim == 1 else precision
            cross = zx.T @ vx
            result -= cross.T @ cho_solve(cho_factor(precision + zx.T @ zx), cross)
    else:
        covariance = noise[np.ix_(visible, visible)].copy()
        if z.shape[1]:
            precision = np.asarray(precision_eta, dtype=float)
            precision = np.diag(precision) if precision.ndim == 1 else precision
            covariance += z @ cho_solve(cho_factor(precision), z.T)
        result = x.T @ cho_solve(cho_factor(covariance), x)
    return 0.5 * (result + result.T)


def posterior_risk(V, W, Z, observed, *, noise=NOISE):
    info = effective_info(V, Z, noise**2, np.ones(Z.shape[1]), observed)
    precision = np.eye(V.shape[1]) + info
    return float(np.sum(W.T * cho_solve(cho_factor(precision), W.T)))


def projector(info, cutoff=1.0):
    eigenvalues, vectors = np.linalg.eigh(info)
    selected = vectors[:, eigenvalues >= cutoff]
    return selected @ selected.T, int(selected.shape[1])


def energy_accounting(ideal, effective, W):
    eye = np.eye(ideal.shape[0])
    ideal_h = eye - cho_solve(cho_factor(eye + ideal), eye)
    effective_h = eye - cho_solve(cho_factor(eye + effective), eye)
    terms = (effective_h, ideal_h - effective_h, eye - ideal_h)
    energy = float(np.sum(W**2))
    if energy == 0:
        return None
    return [float(np.sum((W @ term) * W) / energy) for term in terms]


def teacher_information(case, method, nuisance_scale=1.0):
    visible = HISTORICAL
    # Estimate a standardized central difference from two measured endpoints.
    v = DELTA * case.ir_jacobian
    z = case.endpoint_nuisance * nuisance_scale if method != "raw" else None
    return effective_info(v, z, NOISE**2 / 2, None if z is None else np.ones(z.shape[1]), visible)


def _profile(centers, axis, sigma=SIGMA_CM):
    return np.exp(-0.5 * ((axis[:, None] - centers[None, :]) / sigma) ** 2).sum(axis=1)


def _nuisance(centers, scale):
    base = _profile(centers, IR_AXIS) / scale
    drift = (_profile(centers + 0.5, IR_AXIS) - _profile(centers - 0.5, IR_AXIS)) / scale
    width = (_profile(centers, IR_AXIS, 8.5) - _profile(centers, IR_AXIS, 7.5)) / scale
    slope = (IR_AXIS - IR_AXIS.mean()) / np.ptp(IR_AXIS)
    return np.stack((np.ones_like(base), slope, base, drift, width), axis=1) * NUISANCE_UNITS


def _case(key, record, material, error, historical_jacobians, historical_summary, values):
    frequencies = material["frequency_cm"]
    basis = material["mode_basis"]
    atoms = material["atom_numbers"]
    ir_mask, raman_mask = material["ir_eligible"], material["raman_eligible"]
    directions = np.repeat(np.unique(atoms)[:, None] == atoms[None, :], 3, axis=1)
    dynamics = (basis.T * (np.sign(frequencies) * frequencies**2)) @ basis
    endpoints = []
    for direction in directions:
        pair = []
        for sign in (-1, 1):
            factor = np.exp(-0.5 * DELTA * sign * direction)
            eigen = np.linalg.eigvalsh(dynamics * factor[:, None] * factor[None, :])
            pair.append(np.sign(eigen) * np.sqrt(np.abs(eigen)))
        endpoints.append(pair)
    frequencies_endpoint = np.asarray(endpoints)
    reference = _profile(frequencies[ir_mask], IR_AXIS)
    scale = float(reference.max())
    rendered = np.stack([[_profile(row[ir_mask], IR_AXIS) / scale for row in pair] for pair in frequencies_endpoint])
    nuisance = _nuisance(frequencies[ir_mask], scale)
    perturb = np.stack([[_nuisance(row[ir_mask], scale) for row in pair] for pair in frequencies_endpoint])
    # For the central half-difference, a shared additive offset cancels whereas
    # independent endpoint contributions add in covariance. Split declared
    # nuisance variance equally between the common and independent components.
    d = len(directions)
    shared = 0.5 * (perturb[:, 1] - perturb[:, 0])
    independent = 0.5 * np.concatenate((-perturb[:, 0], perturb[:, 1]), axis=-1)
    pair_z = np.concatenate((shared, independent), axis=-1).transpose(1, 0, 2).reshape(len(IR_AXIS), -1)
    pair_z /= np.sqrt(2.0 * d)
    grid, ji, jr = historical_jacobians(material, analytic=True)
    audit = historical_summary(ji, jr, grid <= 1400, "original_window")
    analytic_modes = -0.5 * frequencies[:, None] * ((basis**2) @ directions.T)
    order = np.argsort(values(record["key_value_pairs"]["frequencies_cm"]))
    formula = str(record["data"]["chemical_formula"])
    family = "-".join(sorted(_elements(formula)))
    return Case(str(key), str(record["key_value_pairs"]["mpid"]), formula, family,
                (reference / scale).astype(np.float32), rendered.astype(np.float32), order[raman_mask],
                frequencies[raman_mask], frequencies_endpoint[..., raman_mask], analytic_modes[raman_mask],
                ji, jr, nuisance, pair_z, audit["pair_noise_rank"],
                audit["below_threshold_raman_derivative_energy_fraction"], float(error))


def _elements(formula):
    return frozenset(re.findall(r"[A-Z][a-z]?", str(formula)))


def _identity_table(bundle):
    path = bundle / "physics_identity.csv"
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        import pandas as pd
        path = bundle / "dec07audit/data/manifest.parquet"
        columns = ["specimen_id", "mineral_species", "filename_species", "formula", "structure_id"]
        rows = pd.read_parquet(path, columns=columns).fillna("").to_dict(orient="records")
    if not rows or not all(key in rows[0] for key in ("formula", "mineral_species", "specimen_id")):
        raise ValueError(f"Incomplete metadata-only contact history: {path}")
    return rows


def prefix_path(bundle):
    explicit = os.environ.get("SBX_CRD_PREFIX")
    if explicit:
        return Path(explicit)
    candidates = [bundle / "dec07_physics_check/crd-prefix.bin"]
    candidates += [parent / "teacher_source/CRD_v1.0.1/Computational_Raman_Database_v1.0.1.zip.part"
                   for parent in (bundle, *bundle.parents)]
    return next((candidate for candidate in candidates if candidate.is_file()), candidates[0])


def build_crd_cases(bundle, seed):
    prefix = prefix_path(bundle)
    with prefix.open("rb") as stream:
        raw = stream.read(PREFIX_BYTES)
    if len(raw) != PREFIX_BYTES:
        raise ValueError(f"CRD cache lacks the frozen 4 MiB prefix: {prefix}")
    historical = bundle / "dec07_physics_check"
    sys.path.insert(0, str(historical))
    try:
        scan = importlib.import_module("crd_prefix_scan")
        old = importlib.import_module("crd_multicrystal_observability")
        visibility = importlib.import_module("visibility_check")
    finally:
        sys.path.remove(str(historical))
    records = 0
    accepted = []
    for key, record in scan.records(raw):
        records += 1
        try:
            if not scan.valid_frequency_record(record):
                continue
            material, error = old.material_case(record)
        except (KeyError, ValueError, TypeError, IndexError):
            continue
        if error <= 0.5:
            accepted.append(_case(key, record, material, error, visibility.jacobians, visibility.summary, scan.values))
    history = json.loads((historical / "crd_multicrystal.json").read_text(encoding="utf-8"))
    expected = {str(row["mpid"]): int(row["full"]["pair_noise_rank"]) for row in history if row["accepted"]}
    result = {case.identity: case.historical_rank for case in accepted}
    rank_deficient = sum(case.historical_rank < case.mode_jacobian.shape[1] for case in accepted)
    if records != 163 or len(accepted) != 43 or rank_deficient != 26 or result != expected:
        raise ValueError(f"Frozen CRD replay mismatch: records={records}, accepted={len(accepted)}, "
                         f"rank_deficient={rank_deficient}, exact_identity_rank_match={result == expected}")
    identity_rows = _identity_table(bundle)
    formulas = {}
    mapped_ids = set()
    for row in identity_rows:
        element_set = _elements(row["formula"])
        if element_set:
            formulas.setdefault(element_set, set()).add(row["mineral_species"])
        mapped_ids.update(str(row.get(key, "")).casefold() for key in ("specimen_id", "structure_id") if row.get(key))
    if not formulas:
        raise ValueError("No empirical formulas to screen CRD chemistry against")

    # Equal element-system groups keep same-chemistry structures and aliases
    # together. Exclude matches to any archive material, including candidates.
    used_proxy_keys, allowed, roster = set(), [], []
    for case in accepted:
        elements = _elements(case.formula)
        duplicate = (case.family, tuple(np.round(case.centers, 2)), tuple(np.round(case.reference, 4)))
        overlap = sorted(formulas.get(elements, set()))
        reason = ""
        if not elements or case.identity.casefold() in mapped_ids or overlap:
            reason = "empirical_identity_or_element_system_overlap"
        elif duplicate in used_proxy_keys:
            reason = "duplicate_chemical_and_spectral_grid"
        else:
            allowed.append(case)
            used_proxy_keys.add(duplicate)
        roster.append(dict(material=case.identity, source_record=case.source_record, formula=case.formula,
                           family=case.family, historical_visible_rank=case.historical_rank,
                           dimensions=case.mode_jacobian.shape[1], historical_invisible=case.historical_invisible,
                           analytic_fd_max_error=case.analytic_fd_max_error, empirical_names=overlap,
                           status=reason or "accepted"))
    families = np.asarray(sorted({case.family for case in allowed}))
    if not len(families):
        raise ValueError("No CRD families remain after conservative contact filtering")
    rng = np.random.default_rng(seed)
    holdout_n = max(1, int(round(len(families) * 0.2))) if len(families) >= 3 else 0
    held = set(rng.permutation(families)[:holdout_n].tolist())
    for row in roster:
        row["theory_partition"] = ("held_family" if row["family"] in held else "fit_family") if row["status"] == "accepted" else "excluded"
    train = [case for case in allowed if case.family not in held]
    test = [case for case in allowed if case.family in held]
    provenance = dict(prefix=str(prefix), prefix_bytes=PREFIX_BYTES, parsed_records=records, historically_accepted=43,
                      historically_rank_deficient=26, roster=roster,
                      accepted_cases=len(allowed), accepted_families=len(families), held_families=sorted(held),
                      empirical_records_without_formula=sum(not _elements(row["formula"]) for row in identity_rows),
                      grouping="equal element system, duplicates by rounded reference IR and Raman mode coordinates",
                      nuisance_scales=NUISANCE_UNITS, nuisance_scale_factors=[0.5, 1, 2],
                      theory_split="leave chemistry families" if held else "structure-only evidence",
                      delta_logmass=DELTA, endpoint_noise=NOISE, unit_peak_profile_sigma_cm=SIGMA_CM,
                      strength_claim="frequency only with fixed strengths")
    return train, test, provenance
