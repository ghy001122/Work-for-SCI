"""Replay the frozen measured-window decision with concealed input interventions."""

import argparse
from copy import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from specbridgex import b_observation as replay
from specbridgex.b_measured import FoldLibrary, MeasuredData, normalize_visible, predict_views
from specbridgex.physics import load_transfer, write_json


class GuardedQuery:
    """View of a copy of the measured data exposed only to the decision path."""

    def __init__(self, source):
        self.__source = source
        self.denied = 0

    @property
    def species(self):
        return self.__source.species

    def truth(self, _rows):
        self.denied += 1
        raise PermissionError("Raman labels are closed until after a decision is frozen")

    def __getattr__(self, name):
        self.denied += 1
        raise PermissionError(f"Decision cannot read the backing data field {name!r}")


def _load_proxy(folder, data, fold, fit, seed):
    roster_path = folder / "proxy_fit_roster.json"
    roster = json.loads(roster_path.read_text(encoding="utf-8"))
    expected = [dict(inner=inner, fit_species=sorted(set(data.species[subtrain])),
                     evaluated_species=sorted(set(data.species[held])))
                for inner, subtrain, held in replay._split_species(data, fit, seed + fold)]
    if (roster["outer_fold"] != fold or tuple(roster["feature_names"]) != replay.FEATURES
            or roster["inner_groups"] != expected):
        raise ValueError(f"Unexpected fit-only cross-fitting roster: {roster_path}")
    path = folder / "proxy.npz"
    with np.load(path, allow_pickle=False) as saved:
        models = {name: {key: saved[f"{name}_{key}"] for key in ("mean", "scale", "coef", "intercept")}
                  for name in ("risk", "gain")}
        fractions, starts = saved["fixed_fractions"], saved["fixed_starts"]
    dims = (len(replay.FEATURES),)
    for model in models.values():
        if (any(model[key].shape != dims for key in ("mean", "scale", "coef"))
                or model["intercept"].shape != ()
                or not all(np.isfinite(value).all() for value in model.values())
                or np.any(model["scale"] <= 0)):
            raise ValueError(f"Invalid frozen risk/gain coefficients: {path}")
    if (tuple(fractions) != replay.FRACTIONS or starts.shape != fractions.shape
            or not np.issubdtype(starts.dtype, np.integer)
            or np.any((starts < 0) | (starts + replay.POINTS > len(replay.IR_AXIS)))):
        raise ValueError(f"Invalid frozen fixed-window starts: {path}")
    return dict(**models, fixed=dict(zip(fractions, starts)))


def _decision(model, data, library, row, raw, visible, legal, proxy, fraction, seed):
    current = replay.view(raw, visible)
    normalized = normalize_visible(current[0][None], current[1][None])
    initial, metadata = predict_views(model, data, library, [row], (current[0][None], current[1][None]))
    if not np.isfinite(initial).all():
        raise ValueError("Non-finite spectrum in the replay")
    info = metadata[0]
    chosen, benefit = replay.choose_window(current, info, fraction, legal, proxy["gain"])
    positions = dict(fixed=replay._fixed_candidate(legal, proxy["fixed"][fraction]),
                     random=replay._pick_random(legal, [seed, row, replay.FRACTIONS.index(fraction), 542]),
                     learned=chosen)
    gain_scores = replay._ridge_eval(proxy["gain"], replay._features(current, info, fraction, legal))
    risk = float(np.clip(replay._ridge_eval(proxy["risk"], replay._features(current, info, fraction, [0]))[0], 0, 1))
    policies = {}
    for policy, start in positions.items():
        local_g = (float(replay._ridge_eval(proxy["gain"], replay._features(current, info, fraction, [start]))[0])
                   if start is not None else 0.)
        actions = replay._actions(risk, float(np.clip(risk - local_g, 0, 1)), start is not None)
        policies[policy] = dict(window_start_index=start, actions=actions)
    return (normalized, initial, gain_scores), dict(retrieval=info, learned_gain=benefit, policies=policies)


def _journal(folder, specimens):
    if not (folder / "predictions.npz").is_file():
        return None
    relevant = {}
    with (folder / "decisions_before_reveal.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["sample_id"] in specimens:
                key = record["sample_id"], record["fraction"], record["policy"]
                if key in relevant:
                    raise ValueError(f"Duplicate frozen decision {key}")
                relevant[key] = record
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        zero = np.isin(saved["sample_id"], list(specimens)) & (saved["fraction"] == 0)
        if np.count_nonzero(zero) != 3 * len(specimens) or not np.array_equal(saved["before"][zero], saved["after"][zero]):
            raise ValueError(f"Archived no-window spectra changed after reveal: {folder}")
    return relevant


def _fit_library(data, fit, device):
    permitted = np.zeros(len(data.ids), dtype=bool)
    permitted[fit] = True
    accessed = set()

    def fit_truth(rows):
        rows = np.asarray(rows)
        if not permitted[rows].all():
            raise PermissionError("The donor library cannot read held Raman specimens")
        accessed.update(rows.tolist())
        return data.truth(rows)

    source = SimpleNamespace(ids=data.ids, species=data.species, truth=fit_truth,
                             mask=data.mask & permitted[:, None], raw=np.where(permitted[:, None], data.raw, 0))
    library = FoldLibrary(source, fit, device)
    if accessed != set(fit) or not np.array_equal(library.indices, fit):
        raise ValueError("The audited donor library differs from the frozen fitting roster")
    return library


def _audit_fold(args, data, fold):
    folder = args.run_root / "observation/measured_window" / f"fold{fold}"
    checkpoint = args.run_root / "B/none/off" / f"fold{fold}" / "transfer.pt"
    fit, held = np.flatnonzero(data.folds != fold), np.flatnonzero(data.folds == fold)
    proxy = _load_proxy(folder, data, fold, fit, args.seed)
    device = torch.device("cpu")
    model = load_transfer(checkpoint, device, fold, data.ids[fit])
    library = _fit_library(data, fit, device)
    original = GuardedQuery(data)
    alternate = copy(data)
    # This fixture reads only the already-authorized Stage 0 training cohort.
    alternate._y, alternate._ymask = (array.copy() for array in data.truth(np.arange(len(data.ids))))
    original_held = alternate._y[held].copy()
    observed = alternate._ymask[held]
    alternate._y[held] = np.where(observed, -4.0 - np.abs(original_held), original_held)
    n_raman = int(np.count_nonzero(observed & (original_held != alternate._y[held])))
    if n_raman != int(np.count_nonzero(observed)) or not n_raman:
        raise ValueError("Raman intervention did not replace every observed held value")
    counterfactual = GuardedQuery(alternate)
    for guard in (original, counterfactual):
        for read in (lambda: guard.truth(held[:1]), lambda: guard._y, lambda: guard.raw):
            try:
                read()
            except PermissionError:
                continue
            raise ValueError("The decision input failed to reject a concealed data read")

    rows = []
    for row in held[np.argsort(-data.mask[held].sum(axis=1), kind="stable")]:
        if all(data.species[previous] != data.species[row] for previous in rows):
            rows.append(int(row))
        if len(rows) == args.specimens_per_fold:
            break
    if len(rows) != args.specimens_per_fold:
        raise ValueError(f"Fold {fold} has too few held species for this specimen request")
    journal = _journal(folder, set(data.ids[rows]))
    if args.require_journal and journal is None:
        raise FileNotFoundError(f"Published replay predictions are required in {folder}")

    cases = []
    for row in rows:
        sample = str(data.ids[row])
        native = data.mask[row]
        for fraction in replay.FRACTIONS:
            visible, legal = replay._windows_for(data, row, fraction, args.seed)
            hidden = native & ~visible
            changed_ir = data.raw[row].copy()
            changed_ir[hidden] = -10_000 - np.abs(changed_ir[hidden])
            hidden_count = int(hidden.sum())
            if int(np.count_nonzero(changed_ir[hidden] != data.raw[row, hidden])) != hidden_count:
                raise ValueError(f"Hidden IR intervention was incomplete for {sample} at fraction {fraction}")
            baseline_arrays, baseline = _decision(model, original, library, row, data.raw[row], visible,
                                                  legal, proxy, fraction, args.seed)
            for label, guarded, signal in (("hidden_ir", original, changed_ir),
                                           ("held_raman", counterfactual, data.raw[row]),
                                           ("both", counterfactual, changed_ir)):
                arrays, decisions = _decision(model, guarded, library, row, signal, visible,
                                              legal, proxy, fraction, args.seed)
                if (decisions != baseline or not all(np.array_equal(a, b) for a, b in zip(arrays, baseline_arrays))):
                    raise ValueError(f"Decision changed in fold {fold} for {sample}, fraction {fraction}, intervention {label}")
            if fraction == 0 and (hidden_count or len(legal) or not np.array_equal(visible, native)):
                raise ValueError(f"Full native coverage generated a legal reveal for {sample}")
            for policy, decision in baseline["policies"].items():
                start = decision["window_start_index"]
                opened = replay._mask_for_window(visible, start)
                if (start is not None and start not in legal) or np.any(opened & ~native):
                    raise ValueError(f"Reveal escaped the legal native mask for {sample}")
                if (np.count_nonzero(opened & ~visible) != (0 if start is None else replay.POINTS)
                        or (start is None and any(record["action"] == "reveal" for record in decision["actions"]))):
                    raise ValueError(f"Decision offered an invalid reveal for {sample}")
                if journal is not None:
                    archived = journal[sample, fraction, policy]
                    expected = dict(**decision, donor_before=baseline["retrieval"]["donor"],
                                    n_initial_visible=int(visible.sum()), n_native=int(native.sum()),
                                    n_legal_windows=len(legal), fold=fold, species=str(data.species[row]))
                    if any(archived[key] != value for key, value in expected.items()):
                        raise ValueError(f"Archived pre-reveal decision differed for {(sample, fraction, policy)}")
            cases.append(dict(sample_id=sample, species=str(data.species[row]), fraction=fraction,
                              concealed_native_ir=hidden_count, legal_windows=len(legal),
                              donor=baseline["retrieval"]["donor"],
                              starts={name: value["window_start_index"] for name, value in baseline["policies"].items()}))
    if original.denied != 3 or counterfactual.denied != 3:
        raise ValueError("Unexpected backing data read during pre-reveal evaluation")
    return dict(fold=fold, fit_species=len(set(data.species[fit])), held_species=len(set(data.species[held])),
                donor_library_raman_specimens=len(library.indices),
                observed_held_raman_values_replaced=n_raman, deliberate_guard_probes_blocked=6,
                checkpoint=str(checkpoint), proxy=str(folder / "proxy.npz"), archived_decisions_checked=journal is not None,
                cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=os.environ.get("SBX_BUNDLE"))
    parser.add_argument("--run-root", type=Path, default=os.environ.get("SBX_OUT"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, action="append", choices=range(4))
    parser.add_argument("--specimens-per-fold", type=int, default=2)
    parser.add_argument("--require-journal", action="store_true")
    parser.add_argument("--seed", type=int, choices=[2026], default=2026)
    args = parser.parse_args()
    if args.bundle is None or args.run_root is None or args.specimens_per_fold < 1:
        parser.error("Pass --bundle, --run-root and a positive --specimens-per-fold")
    torch.set_num_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(status="running", seed=args.seed, device="cpu", phase="before_reveal",
                   input_scope="frozen Stage 0 training cohort only (160 specimens, 88 species)",
                   independent_raman_accessed=False, folds=[],
                   interventions=["concealed native IR", "held-outer Raman", "both"],
                   exact_invariants=["visible-normalized IR", "fresh initial Raman prediction",
                                     "fresh donor and retrieval diagnostics", "gain scores",
                                     "fixed, random and learned windows", "all window/Raman action costs"])
    try:
        data = MeasuredData(args.bundle, raw_required=True)
        receipt["training_source"] = str(data.source)
        receipt["raw_ir_source"] = data.raw_source
        for fold in dict.fromkeys(args.fold or range(4)):
            receipt["folds"].append(_audit_fold(args, data, fold))
    except (AssertionError, KeyError, OSError, RuntimeError, ValueError) as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(args.out, receipt)
        raise SystemExit(receipt["error"]) from error
    receipt["status"] = "passed"
    write_json(args.out, receipt)
    print(args.out)


if __name__ == "__main__":
    main()
