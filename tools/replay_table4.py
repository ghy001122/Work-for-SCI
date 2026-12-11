"""CPU replay of Table 4 from the public observation ledger or the original RRUFF ZIP files.

The independent implementation is adapted from the scorer used for the clean-archive
replay. The public release stores direct predictions and rebuilds both corrected arrays.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from bisect import bisect_left, insort
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks, peak_widths

RUN = Path(__file__).resolve().parents[1] / "evidence/physpec-table4-20261211"
EXT = RUN / "external"
GRID = np.arange(180.0, 1429.0, 2.0)
MEASURES = (
    "macro_peak_f1",
    "rmse",
    "false_peaks_per_spectrum",
    "recall",
    "pearson_r",
    "sam_rad",
    "si_truth_width",
    "si_pred_width",
)
POINTS = ("fp130", "fp100")
METHOD = {
    "locked_neural": "PhyPeak-Net_S4_B10_full",
    "locked_simple": "S4_B10",
    "B": "B",
    "B_G": "B_G",
    "no_action_same_c_g": "no_action_same_c_g",
    "no_query_same_capacity": "no_query_same_capacity",
    "PLS2": "PLS2",
    "1D-CNN-Bridge": "1D-CNN-Bridge",
    "1D-VAE": "1D-VAE",
    "1D-ResUNet": "1D-ResUNet",
}
ROLES = tuple(METHOD)
MEASURED = (
    "tp",
    "fp",
    "fn",
    "rmse",
    "pearson_r",
    "sam_rad",
    "si_true_n",
    "si_pred_n",
    "si_truth_width",
    "si_pred_width",
    "common_peaks",
    "height_error",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text("utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def mean(v):
    a = [float(n) for n in v if np.isfinite(n)]
    return math.fsum(a) / len(a) if a else np.nan


def reconstruct(buf):
    rows = [
        s.strip()
        for s in buf.decode("utf-8-sig", errors="replace").splitlines()
        if s.strip() and not s.strip().startswith("#")
    ]
    if rows and re.fullmatch(r"[A-Za-z][A-Za-z0-9_ ]*", rows[0]):
        rows = rows[1:]
    coords = defaultdict(list)
    for row in rows:
        fields = row.split(",") if "," in row else row.split()
        if len(fields) != 2:
            raise ValueError("Unusable numeric row")
        x, y = map(float, fields)
        if np.isfinite(x) and np.isfinite(y):
            coords[x].append(y)
    x = np.array(sorted(coords))
    if len(x) < 2:
        raise ValueError("Insufficient coordinates")
    y = np.array([mean(coords[k]) for k in x])
    spans = np.split(np.arange(len(x)), np.where(np.diff(x) > 5 * np.median(np.diff(x)))[0] + 1)
    v = np.full(len(GRID), np.nan)
    for ix in spans:
        selected = (GRID >= x[ix[0]]) & (GRID <= x[ix[-1]])
        v[selected] = np.interp(GRID[selected], x[ix], y[ix])
    ok = np.isfinite(v)
    if not ok.any():
        raise ValueError("No supported frozen-grid bins")
    vals = v[ok]
    signal = np.zeros(625, np.float32)
    if np.ptp(vals) > 0:
        signal[ok] = (vals - vals.min()) / np.ptp(vals)
    return signal, ok


def segment_features(x):
    raw, props = find_peaks(x, prominence=0.1)
    keep = []
    for i in raw[np.argsort(-x[raw], kind="stable")]:
        pos = bisect_left(keep, int(i))
        if (pos and i - keep[pos - 1] < 4) or (pos < len(keep) and keep[pos] - i < 4):
            continue
        insort(keep, int(i))
    prom = dict(zip(raw, props["prominences"]))
    si = find_peaks(x, height=0.05, prominence=0.02)[0]
    widths = 2 * peak_widths(x, si, rel_height=0.5)[0] if len(si) else []
    return np.asarray(keep, int), prom, widths


class ReferenceTarget:
    def __init__(self, y, m):
        indices = np.flatnonzero(m)
        groups = np.split(indices, np.where(np.diff(indices) != 1)[0] + 1)
        self.sections = []
        self.y = y[m].astype(float)
        self.mask = m
        self.widths = []
        for v in groups:
            sl = slice(int(v[0]), int(v[-1]) + 1)
            centres, prom, w = segment_features(y[sl].astype(float))
            self.sections.append((sl, centres, prom))
            self.widths.extend(w)

    def measure(self, p):
        tp = fp = fn = 0
        log_errors = {}
        widths = []
        for sl, truth, truth_prom in self.sections:
            pred, prom, w = segment_features(p[sl].astype(float))
            widths.extend(w)
            n = 0
            if len(truth) and len(pred):
                cm = 2 * np.abs(truth[:, None] - pred[None, :])
                i, j = linear_sum_assignment(np.where(cm <= 8, cm / 8.0, min(cm.shape) + 1))
                for a, b in zip(i, j):
                    if cm[a, b] <= 8:
                        n += 1
                        log_errors[sl.start + truth[a]] = math.log(prom[pred[b]] + 1e-6) - math.log(
                            truth_prom[truth[a]] + 1e-6
                        )
            tp += n
            fp += len(pred) - n
            fn += len(truth) - n
        a = p[self.mask].astype(float)
        b = self.y
        ca, cb = a - a.mean(), b - b.mean()
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        cnorm = np.linalg.norm(ca) * np.linalg.norm(cb)
        vals = dict(
            tp=tp,
            fp=fp,
            fn=fn,
            rmse=np.linalg.norm(a - b) / np.sqrt(len(b)),
            pearson_r=np.dot(ca, cb) / cnorm if cnorm and np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan,
            sam_rad=math.acos(np.clip(np.dot(a, b) / norm, -1, 1)) if norm else np.nan,
            si_truth_width=mean(self.widths),
            si_pred_width=mean(widths),
            si_true_n=len(self.widths),
            si_pred_n=len(widths),
            common_peaks=np.nan,
            height_error=np.nan,
        )
        return vals, log_errors


def checked_roster():
    event = read_json(EXT / "UNBLIND_EVENT.json")
    lock = event["binding"]
    state = read_json(EXT / "registration_status.json")
    protocol = read_json(RUN / "protocol.json")
    require(
        event["sequence"] == 1
        and state["event_id"] == event["event_id"]
        and state["unblind_events"] == 1
        and state["status"] == "scored",
        "Inconsistent adjudication",
    )
    require(
        set(lock["roles"]) == set(METHOD) and set(lock["points"]) == set(POINTS),
        "Different prediction panel",
    )
    require(
        protocol["original_protocol_sha256"] == lock["protocol_sha256"], "Wrong registered protocol version"
    )
    for file, expected in protocol["roster_sha256"].items():
        require(sha(RUN / file) == expected, file)
    require(
        sha(RUN / "external_observations_metadata.csv") == lock["roster_sha256"], "Wrong observation roster"
    )
    audit = read_rows(RUN / "historical_ir_audit.csv")
    require(
        sha(RUN / "historical_ir_audit.csv") == lock["historical_audit_sha256"],
        "Historical IR audit differs",
    )
    valid = sum(
        int(r["n_common"]) >= 100
        and float(r["r"]) >= 0.95
        and float(r["e"]) <= 0.05
        and float(r["J"]) >= 0.90
        and float(r["d"]) >= 0.50
        and r["assessable"] == "True"
        for r in audit
    )
    require(
        valid == len(audit) == 160
        and all(r["hard_anomaly"] == "False" for r in audit)
        and lock["grade"] == state["grade"] == "A",
        "Historical comparison does not support grade A",
    )
    reasons = set(protocol["cohort_definition"]["exact_reason_codes"])
    screened = {
        r["specimen_id"]: r["canonical_species"]
        for r in read_rows(RUN / "screening.csv")
        if r["admission_review"] == "pending" and set(r["reason_codes"].split("|")) == reasons
    }
    meta = {r["specimen_id"]: r["species"] for r in read_rows(RUN / "external_ir_roster.csv")}
    require(meta == screened and len(meta) == 394 and len(set(meta.values())) == 305, "IR cohort differs")
    registered = read_rows(RUN / "external_observations_metadata.csv")
    observations = {r["observation_id"]: r for r in lock["allowed_observations"]}
    require(
        len(observations) == len(registered) == 736
        and len({(x["specimen_id"], x["wavelength_nm"]) for x in registered}) == 736,
        "Observation ID, specimen or wavelength mismatch",
    )
    for row in registered:
        signed = observations[row["observation_id"]]
        require(
            all(signed[k] == v for k, v in row.items())
            and row["species"] == meta[row["specimen_id"]]
            and row["orientation"] == "unoriented",
            row["observation_id"],
        )
    return event, meta, observations


def predictions(lock, strict_npz):
    folder = RUN / "predictions"
    seals = read_json(folder / "PARTIAL_SEALS.json")
    versions = read_json(folder / "index.json")
    require(
        sha(folder / "PARTIAL_SEALS.json") == lock["seal_receipt_sha256"]
        and seals["files"] == lock["predictions"]
        and set(versions) == set(seals["files"]),
        "Partial seal differs",
    )
    meta = read_rows(RUN / "external_ir_roster.csv")
    spectra = {}
    exact = 0
    for role in METHOD:
        missing = set(lock["accepted_deployment_failures"]) if role in lock["affected_roles"] else set()
        roster = [row for row in meta if row["specimen_id"] not in missing]
        for point in POINTS:
            key = f"{role}/{point}.npz"
            path = folder / key
            require(sha(path) == versions[key]["direct_file_sha256"], key)
            with np.load(path, allow_pickle=False) as file:
                core = {k: file[k] for k in ("sample_id", "species", "raman_axis", "pred")}
            ids = list(core["sample_id"])
            require(
                ids == [x["specimen_id"] for x in roster]
                and list(core["species"]) == [x["species"] for x in roster],
                key,
            )
            np.testing.assert_array_equal(core["raman_axis"], GRID)
            d = core["pred"].astype(float)
            require(d.shape == (len(ids), 625) and np.isfinite(d).all() and d.min() >= 0, key)
            arr = {"direct": d}
            for wave in (780, 785):
                scaled = d * ((1e7 / wave - GRID) / (1e7 / 514 - GRID)) ** 4
                area = scaled.sum(axis=-1, keepdims=True)
                ratio = np.divide(
                    d.sum(axis=-1, keepdims=True), area, out=np.zeros_like(area), where=area > 0
                )
                arr[wave] = scaled * ratio
                np.testing.assert_allclose(arr[wave].sum(1), d.sum(1), rtol=5e-13, atol=2e-13)
            # NPZ bytes also depend on the NumPy/ZIP writer. The numerical checks above are portable.
            stream = io.BytesIO()
            np.savez_compressed(stream, **core, corrected_780=arr[780], corrected_785=arr[785])
            same = hashlib.sha256(stream.getvalue()).hexdigest() == seals["files"][key]["sha256"]
            if strict_npz:
                require(same, "Different NPZ bytes after reconstruction: " + key)
            exact += int(same)
            spectra[role, point] = ({sid: i for i, sid in enumerate(ids)}, arr)
    return spectra, exact


def load_ledger(observations, spectra):
    frame = pd.read_csv(
        EXT / "external_specimens.csv", dtype={"observation_id": str}, float_precision="round_trip"
    )
    require(
        len(frame) == 21820 and not frame.duplicated(["observation_id", "role", "point", "readout"]).any(),
        "Observation ledger has missing or duplicate entries",
    )
    rows = []
    for r in frame.itertuples(index=False):
        obs = observations[r.observation_id]
        expected = (
            obs["specimen_id"],
            obs["species"],
            int(obs["wavelength_nm"]),
            obs["quality_level"],
            METHOD[r.role],
        )
        require(
            (r.specimen_id, r.species, r.wavelength_nm, r.quality_level, r.method) == expected,
            r.observation_id,
        )
        allowed = ("direct",) if r.wavelength_nm == 532 else ("direct", "placzek")
        covered = r.specimen_id in spectra[r.role, r.point][0]
        require(
            r.readout in allowed
            and r.target_scorable
            and r.prediction_covered == covered
            and r.scored == covered,
            "Coverage differs: " + r.observation_id,
        )
        if r.scored and r.wavelength_nm != 532:
            require(
                np.isfinite(r.height_error) == (r.common_peaks >= 2), "Wrong relative-height denominator"
            )
        rows.append(
            dict(
                id=r.observation_id,
                sid=r.specimen_id,
                sp=r.species,
                wave=r.wavelength_nm,
                quality=r.quality_level,
                role=r.role,
                point=r.point,
                readout=r.readout,
                covered=covered,
                scored=r.scored,
                **{k: getattr(r, k) for k in MEASURED},
            )
        )
    return rows


def rescore(archives, observations, spectra, ledger):
    sources = {r["observation_id"]: r for r in read_rows(EXT / "target_manifest.csv")}
    require(sources.keys() == observations.keys(), "Target manifest differs")
    rows = []
    with ExitStack() as stack:
        zips = {
            name: stack.enter_context(ZipFile(archives / name))
            for name in ("excellent_unoriented.zip", "fair_unoriented.zip")
        }
        for ident, obs in observations.items():
            body = zips[obs["zip"]].read(obs["member"])
            require(
                len(body) == obs["bytes"]
                and hashlib.sha256(body).hexdigest() == sources[ident]["source_sha256"],
                f"RRUFF member revision differs: {obs['member']}",
            )
            gt = ReferenceTarget(*reconstruct(body))
            wave = int(obs["wavelength_nm"])
            modes = {"direct": "direct"}
            if wave != 532:
                modes["placzek"] = wave
            for (role, point), (idx, arr) in spectra.items():
                sid = obs["specimen_id"]
                covered = sid in idx
                scores = {}
                if covered:
                    scores = {mode: gt.measure(arr[key][idx[sid]]) for mode, key in modes.items()}
                    if wave != 532:
                        matched = sorted(scores["direct"][1].keys() & scores["placzek"][1].keys())
                        for metrics, errors in scores.values():
                            metrics["common_peaks"] = len(matched)
                            if len(matched) >= 2:
                                v = np.array([errors[k] for k in matched])
                                i, j = np.triu_indices(len(v), 1)
                                metrics["height_error"] = np.median(abs(v[i] - v[j]))
                for mode in modes:
                    values = scores[mode][0] if covered else {}
                    rows.append(
                        dict(
                            id=ident,
                            sid=sid,
                            sp=obs["species"],
                            wave=wave,
                            quality=obs["quality_level"],
                            role=role,
                            point=point,
                            readout=mode,
                            covered=covered,
                            scored=covered,
                            **values,
                        )
                    )
    maximum = checkframe(
        pd.DataFrame(ledger), pd.DataFrame(rows), ["id", "role", "point", "readout"], MEASURED, tol=5e-8
    )
    return rows, maximum


def tally(records, prefix):
    return {
        prefix + "_observations": len({r["id"] for r in records}),
        prefix + "_specimens": len({r["sid"] for r in records}),
        prefix + "_species": len({r["sp"] for r in records}),
    }


def groups(rows):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["sp"]][r["wave"]].append(r)
    return by


def pooled(rows, metric):
    if metric == "macro_peak_f1" or metric == "recall":
        tp = sum(x["tp"] for x in rows)
        fn = sum(x["fn"] for x in rows)
        fp = sum(x["fp"] for x in rows)
        if metric == "recall":
            return tp / (tp + fn) if tp + fn else np.nan
        return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    key = "fp" if metric == "false_peaks_per_spectrum" else metric
    return mean(r[key] for r in rows)


def species_values(rows, metric):
    return {
        s: mean(pooled(group, metric) for group in wavelengths.values())
        for s, wavelengths in groups(rows).items()
    }


def absolute(rows, edges):
    ok = [r for r in rows if r["scored"]]
    out = {
        **tally(rows, "registered"),
        **tally([r for r in rows if r["covered"]], "covered"),
        **tally(ok, "scored"),
    }
    for key in MEASURES:
        out[key] = mean(species_values(ok, key).values())
    for key in ("pearson_r", "sam_rad", "si_truth_width", "si_pred_width"):
        out.update(tally([r for r in ok if np.isfinite(r[key])], "valid_" + key))
    recall_rows = []
    hist = np.zeros((2, len(edges) + 2))
    for wavelengths in groups(ok).values():
        for part in wavelengths.values():
            if any(r["tp"] + r["fn"] for r in part):
                recall_rows.extend(part)
            wt = 1 / (len(wavelengths) * len(part))
            for r in part:
                for i, metric in enumerate(("si_truth_width", "si_pred_width")):
                    v = r[metric]
                    j = 1 + np.searchsorted(edges, v, side="right") if np.isfinite(v) else 0
                    hist[i, j] += wt
    out.update(tally(recall_rows, "valid_recall"))
    out.update(tally(ok, "valid_si_width_js"))
    if ok:
        distributions = hist / hist.sum(1, keepdims=True)
        mid = distributions.mean(0)
        divergences = []
        for dist in distributions:
            pos = dist > 0
            divergences.append(np.dot(dist[pos], np.log2(dist[pos] / mid[pos])))
        out["si_width_js"] = mean(divergences)
    else:
        out["si_width_js"] = np.nan
    return out


def contrast(left, right, metric, level):
    a = {r["id"]: r for r in left}
    b = {r["id"]: r for r in right}
    require(a.keys() == b.keys(), "Different observations in paired arms")
    cov = [k for k in a if a[k]["covered"] and b[k]["covered"]]
    scored = [k for k in cov if a[k]["scored"] and b[k]["scored"]]
    ok = (
        scored
        if metric != "height_error"
        else [k for k in scored if np.isfinite(a[k][metric]) and np.isfinite(b[k][metric])]
    )
    xx = species_values([a[k] for k in ok], metric)
    yy = species_values([b[k] for k in ok], metric)
    delta = np.array([xx[k] - yy[k] for k in sorted(xx)])
    lo = hi = np.nan
    if len(delta) > 1:
        rng = np.random.default_rng(2026)
        chunks = [delta[rng.integers(0, len(delta), size=(200, len(delta)))].mean(1) for _ in range(50)]
        lo, hi = np.percentile(np.concatenate(chunks), [50 * (1 - level), 50 * (1 + level)])
    return {
        **tally(left, "registered"),
        **tally([a[k] for k in cov], "covered"),
        **tally([a[k] for k in scored], "spectrum_scorable"),
        **tally([a[k] for k in ok], "scored"),
        "left_mean": mean(xx.values()),
        "right_mean": mean(yy.values()),
        "delta": mean(delta),
        "lower": lo,
        "upper": hi,
        "ci_level": level,
        "bootstrap_replicates": 10000 if len(delta) > 1 else 0,
        "positive_species": int((delta > 0).sum()),
        "zero_species": int((delta == 0).sum()),
        "negative_species": int((delta < 0).sum()),
    }


def checkframe(actual, expected, keys, cols, tol=2e-11):
    x = actual.set_index(keys, verify_integrity=True).sort_index()
    y = expected.set_index(keys, verify_integrity=True).sort_index()
    if not x.index.equals(y.index):
        raise ValueError("Replay identifiers differ: " + str(keys))
    maxima = {}
    for k in cols:
        a = x[k].to_numpy(dtype=float)
        b = y[k].to_numpy(dtype=float)
        np.testing.assert_allclose(a, b, equal_nan=True, rtol=0, atol=tol, err_msg=k)
        v = np.abs(a - b)
        maxima[k] = float(np.nanmax(v)) if np.isfinite(v).any() else 0.0
    return max(maxima.values(), default=0.0)


def replay(output, archives, strict_npz):
    event, meta, observations = checked_roster()
    lock = event["binding"]
    spectra, exact = predictions(lock, strict_npz)
    rows = load_ledger(observations, spectra)
    detail_diff = None
    if archives:
        rows, detail_diff = rescore(archives, observations, spectra, rows)
    width = EXT / "si_development_widths.csv"
    require(sha(width) == lock["si_development_widths_sha256"], "SI reference differs")
    fit = pd.read_csv(width, float_precision="round_trip").si_truth_fwhm.dropna()
    edges = np.unique(np.quantile(fit, np.linspace(0, 1, 11)))[1:-1]
    sets = defaultdict(list)
    for row in rows:
        sets[row["role"], row["point"], row["readout"]].append(row)
    abs_rows, pa, pb = [], [], []
    for (role, point, mode), rr in sets.items():
        for label in ("all", "excellent_only"):
            for scope in ("union", 532, 780, 785) if mode == "direct" else (780, 785):
                part = [
                    r
                    for r in rr
                    if (label == "all" or r["quality"] == "excellent")
                    and (scope == "union" or scope == r["wave"])
                ]
                abs_rows.append(
                    dict(
                        role=role,
                        point=point,
                        readout=mode,
                        wavelength_scope=str(scope),
                        quality_scope=label,
                        **absolute(part, edges),
                    )
                )
    for left, refs in (
        ("locked_simple", ["B", "B_G", *ROLES[6:]]),
        ("locked_neural", ["locked_simple", "no_action_same_c_g"]),
    ):
        for right in refs:
            for metric in ("macro_peak_f1", "rmse"):
                primary = left == "locked_simple" and right in ("B", "B_G") and metric == "macro_peak_f1"
                level = 0.975 if primary else 0.95
                pa.append(
                    dict(
                        left_role=left,
                        right_role=right,
                        endpoint=metric,
                        family="primary" if primary else "secondary",
                        **contrast(
                            sets[left, "fp130", "direct"], sets[right, "fp130", "direct"], metric, level
                        ),
                    )
                )
    for role in ROLES:
        for point in POINTS:
            for wave in (780, 785):
                a = [r for r in sets[role, point, "placzek"] if r["wave"] == wave]
                b = [r for r in sets[role, point, "direct"] if r["wave"] == wave]
                for metric in ("rmse", "macro_peak_f1", "height_error"):
                    pb.append(
                        dict(
                            role=role,
                            point=point,
                            wavelength_nm=wave,
                            endpoint=metric,
                            **contrast(a, b, metric, 0.95),
                        )
                    )
    verification = {}
    recomputed = {}
    for name, items, keys in (
        ("Table4A", abs_rows, ["role", "point", "readout", "quality_scope", "wavelength_scope"]),
        ("Table4A_paired", pa, ["left_role", "right_role", "endpoint", "family"]),
        ("Table4B", pb, ["role", "point", "wavelength_nm", "endpoint"]),
    ):
        actual = pd.read_csv(RUN / f"tables/{name}.csv", float_precision="round_trip")
        if name == "Table4A":
            require(
                actual.top1.isna().all() and actual.hard341.isna().all(),
                "Unexpected external retrieval scores",
            )
        expected = pd.DataFrame(items)
        diff = checkframe(actual, expected, keys, [k for k in expected if k not in keys])
        recomputed[name] = expected
        verification[name] = dict(rows=len(expected), max_absolute_difference=diff)
    receipt = dict(
        verified=True,
        event_id=event["event_id"],
        unblind_events=event["sequence"],
        input_mode="original_members" if archives else "observation_ledger",
        registered_specimens=len(meta),
        original_members_scored=len(observations) if archives else 0,
        observation_readouts=len(rows),
        reconstructed_npz_hash_matches=exact,
        prediction_files=len(spectra),
        observation_max_absolute_difference=detail_diff,
        tables=verification,
    )
    if output.is_relative_to(RUN.resolve()):
        raise ValueError("Use an output directory outside the source snapshot")
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in recomputed.items():
        frame.to_csv(output / f"{name}.csv", index=False, na_rep="NA")
    (output / "VERIFIED.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("replayed_table4"), help="Recomputed tables and receipt"
    )
    parser.add_argument(
        "--archives", type=Path, help="Folder containing the two original RRUFF unoriented ZIPs"
    )
    parser.add_argument(
        "--strict-npz", action="store_true", help="Require byte-identical reconstructed preblind containers"
    )
    args = parser.parse_args()
    replay(args.out.resolve(), args.archives, args.strict_npz)
