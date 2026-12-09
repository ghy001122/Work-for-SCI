"""P0 flagship scheduler, half-fold release-point validator and live scoreboard.

Run from the implementing project's root on Linux. --report-only uses CPU and
existing release-point predictions. The outer sprint1_lanes.sh owns P0/P1.
"""
import argparse
import contextlib
import csv
import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


POINTS = {"raw050": None, "fp100": 1.0, "fp130": 1.3}
ARMS = ("F1", "F2", "F3", "F4")
THRESHOLD_COLUMNS = ["score_half", "operating_point", "threshold", "calibration_status",
                     "adapt_fp_per_spectrum", "adapt_recall"]
METRICS = ["rmse", "peak_f1", "fp_per_spectrum", "hard341_tp", "hard341_n",
           "top1", "delta_peak_f1", "delta_hard341_tp", "recall"]


@contextlib.contextmanager
def locked(path, nonblocking=False):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        mode = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
        try:
            fcntl.flock(handle, mode)
        except BlockingIOError as exc:
            raise RuntimeError("Another scheduler is already writing this run directory") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def write_text(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                     delete=False) as stream:
        stream.write(value)
        temp = stream.name
    os.replace(temp, str(path))


def write_table(path, columns, rows):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=str(path.parent), delete=False) as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)
        temp = stream.name
    os.replace(temp, str(path))


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def publish_npz(path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), suffix=".npz", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        np.savez_compressed(str(tmp), **fields)
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink()


def threshold_value(value):
    if value == "ALL_OFF":
        return np.inf
    result = float(value)
    if (not math.isfinite(result) or not 0 <= result <= 1
            or abs(result * 20 - round(result * 20)) > 1e-7):
        raise ValueError("Unknown release threshold: " + str(value))
    return result


def threshold_ledger(path):
    rows = read_table(path)
    result = {}
    for row in rows:
        row = {k: row[k] for k in THRESHOLD_COLUMNS}
        key = (int(row["score_half"]), row["operating_point"])
        point = key[1]
        if point not in POINTS or key[0] not in (0, 1) or key in result:
            raise ValueError("Wrong half/operating point or repeated row: {}".format(path))
        tau = threshold_value(row["threshold"])
        status = row["calibration_status"]
        if point == "raw050":
            if tau != 0.50 or status != "fixed":
                raise ValueError("raw050 must be fixed at 0.50")
        else:
            fp = float(row["adapt_fp_per_spectrum"])
            recall = float(row["adapt_recall"])
            if not math.isfinite(fp) or fp < 0 or not 0 <= recall <= 1:
                raise ValueError("Nonfinite/invalid adaptation metric: {}".format(path))
            if status == "feasible" and fp > POINTS[point] + 1e-12:
                raise ValueError("Adaptation selected a point outside its budget: {}".format(path))
            if status == "infeasible" and fp <= POINTS[point] + 1e-12:
                raise ValueError("Infeasible requires the scored minimum-FP fallback outside budget")
            if status not in ("feasible", "infeasible"):
                raise ValueError("Unknown calibration status: " + status)
        result[key] = row
    if len(result) != len(POINTS) * 2:
        raise ValueError("Expected both half-folds and all three operating points: {}".format(path))
    return result


class FoldMerger:
    def __init__(self, audit):
        path = audit / "work/s0-v32-20261202/SpectroGen_S0/train_with_source_params.npz"
        with np.load(str(path), allow_pickle=False) as data:
            self.ids = data["sample_id"].astype(str)
            self.species = data["species"].astype(str)
            self.folds = data["fold"]
            self.axis = data["raman_axis"]
            if set(data["split"].astype(str)) != {"train"}:
                raise ValueError("Expected OOF training-side roster")
        if len(set(self.ids)) != len(self.ids) or set(self.folds) != set(range(4)):
            raise ValueError("Expected the original four-fold training roster")
        self.index = {name: i for i, name in enumerate(self.ids)}
        self.halves = np.full(len(self.ids), -1, dtype=int)
        path = audit / "runs/autodl/s1-r1-seed2026-20261202/first_round/assignments.csv"
        for row in read_table(path):
            i = self.index[row["sample_id"]]
            half = int(row["scored_half"])
            if (self.halves[i] != -1 or half not in (0, 1) or int(row["fold"]) != self.folds[i]
                    or row["species"] != self.species[i]):
                raise ValueError("Historical scored-half roster mismatch")
            self.halves[i] = half
        if (self.halves < 0).any():
            raise ValueError("Missing historical scored half")

    def predictions(self, path, fold, point, ledger):
        with np.load(str(path), allow_pickle=False) as z:
            ids = z["sample_id"].astype(str)
            expected = self.ids[self.folds == fold]
            if len(ids) != len(expected) or set(ids) != set(expected):
                raise ValueError("Fold roster mismatch in {}".format(path))
            ix = np.array([self.index[item] for item in ids])
            thresholds = np.array([threshold_value(ledger[self.halves[i], point]["threshold"])
                                   for i in ix])
            used = z["applied_threshold"]
            if (used.shape != thresholds.shape or
                    not np.allclose(used, thresholds, rtol=0.0, atol=1e-7)):
                raise ValueError("Per-query applied threshold disagrees with adaptation ledger: {}".format(path))
            ok = (np.array_equal(z["fold"], self.folds[ix]) and
                  np.array_equal(z["species"].astype(str), self.species[ix]) and
                  np.array_equal(z["raman_axis"], self.axis) and
                  str(z["operating_point"].item()) == point and
                  float(z["missing_fraction"]) == 0.0)
            pred = z["pred"]
            if not ok or pred.shape != (len(ids), len(self.axis)) or not np.isfinite(pred).all():
                raise ValueError("Prediction schema/axis/finiteness mismatch in {}".format(path))
            return ix, pred.copy(), thresholds

    def validate_fold(self, folder, fold):
        ledger = threshold_ledger(folder / "thresholds.csv")
        for point in POINTS:
            for name in ("correct", "query_swap"):
                self.predictions(folder / point / (name + ".npz"), fold, point, ledger)
        return ledger

    def collect(self, folder, seed, arm, name, point, ledgers):
        pred = np.empty((len(self.ids), len(self.axis)), dtype=np.float64)
        used = np.empty(len(self.ids))
        for fold, ledger in enumerate(ledgers):
            path = folder / ("fold" + str(fold)) / point / (name + ".npz")
            ix, spectrum, thresholds = self.predictions(path, fold, point, ledger)
            pred[ix] = spectrum
            used[ix] = thresholds
        dest = folder / point
        dest.mkdir(exist_ok=True)
        path = dest / (name + ".npz")
        publish_npz(path, dict(pred=pred, sample_id=self.ids, species=self.species,
                              fold=self.folds, raman_axis=self.axis, missing_fraction=0.,
                              seed=seed, variant=arm, operating_point=point,
                              applied_threshold=used, score_half=self.halves))
        return path


def score_arm(args, arm, folder, merger, audit):
    ledgers = [threshold_ledger(folder / ("fold" + str(f)) / "thresholds.csv") for f in range(4)]
    report = folder / "report"
    report.mkdir(exist_ok=True)
    live_row = dict(model=arm, threshold_map=("thresholds.csv" if args.report_variant else
                                               str(Path(arm) / "report/thresholds.csv")))
    ledger_rows = []
    for fold, ledger in enumerate(ledgers):
        ledger_rows.extend({"fold": fold, **row} for row in ledger.values())
    for point, budget in POINTS.items():
        correct = merger.collect(folder, args.seed, arm, "correct", point, ledgers)
        swap = merger.collect(folder, args.seed, arm, "query_swap", point, ledgers)
        point_dir = report / point
        point_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(folder)) as tmp:
            stage = Path(tmp)
            cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "report/race_report.py"),
                   "--root", str(audit), "--model", arm + "=" + str(correct),
                   "--query-swap", arm + "=" + str(swap), "--out", str(stage)]
            with (point_dir / "score.log").open("w", encoding="utf-8") as log:
                subprocess.run(cmd, check=True, stdout=log)
            records = [r for r in read_table(stage / "summary.csv") if r["condition"] == "correct"]
            if len(records) != 1:
                raise ValueError("Incomplete {} scoreboard".format(point))
            row = records[0]
            for metric in METRICS:
                if not math.isfinite(float(row[metric])):
                    raise ValueError("Missing/nonfinite {} for {}".format(metric, point))
                live_row[point + "_" + metric] = row[metric]
            for item in stage.iterdir():
                os.replace(str(item), str(point_dir / item.name))
        thresholds = {"f{}h{}".format(f, h): ledger[h, point]["threshold"]
                      for f, ledger in enumerate(ledgers) for h in (0, 1)}
        statuses = [ledger[h, point]["calibration_status"] for ledger in ledgers for h in (0, 1)]
        live_row[point + "_thresholds"] = json.dumps(thresholds, separators=(",", ":"))
        live_row[point + "_n_infeasible_halves"] = statuses.count("infeasible")
        actual_ok = budget is not None and float(row["fp_per_spectrum"]) <= budget + 1e-12
        live_row[point + "_meets_actual_fp"] = "" if budget is None else int(actual_ok)
        live_row[point + "_budget_eligible"] = ("" if budget is None else
                                                int(actual_ok and "infeasible" not in statuses))
    write_table(report / "thresholds.csv", ["fold"] + THRESHOLD_COLUMNS, ledger_rows)
    write_table(report / "live_row.csv", list(live_row), [live_row])
    if not args.report_variant:
        refresh_scoreboard(folder.parent)
    priority = "P1" if args.report_variant else "P0"
    print("SCORED {} {}: raw050 / fp100 / fp130 -> {}".format(priority, arm, report), flush=True)


def refresh_scoreboard(out):
    with locked(out / ".scoreboard.lock"):
        records = []
        for path in sorted(out.glob("F[1-4]/report/live_row.csv")):
            rows = read_table(path)
            if len(rows) != 1 or rows[0]["model"] != path.parents[1].name:
                raise ValueError("Invalid live row: {}".format(path))
            records += rows
        if not records:
            return
        write_table(out / "race_live.csv", list(records[0]), records)
        if {r["model"] for r in records} == set(ARMS):
            write_text(out / "P0_FLAGSHIPS_SCORED", "F1 F2 F3 F4: raw050 fp100 fp130\n")


def run(args):
    arms = list(dict.fromkeys(args.arms))
    gpu_ids = [x.strip() for x in args.gpus.split(",") if x.strip()]
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("Supply unique device IDs with --gpus")
    bundle = args.bundle.resolve()
    audit = bundle / "dec07audit"
    config = args.config.resolve()
    out = args.out.resolve() / ("seed-" + str(args.seed))
    merger = FoldMerger(audit)
    if args.report_variant or args.variant_dir:
        if not (args.report_only and args.report_variant and args.variant_dir):
            raise ValueError("--report-variant and --variant-dir require one another and --report-only")
        dest = args.variant_dir.resolve()
        with locked(dest / ".report.lock", nonblocking=True):
            score_arm(args, "F3_" + args.report_variant, dest, merger, audit)
        return 0
    if args.plan:
        for arm in arms:
            print("P0 {} GPUs={} folds=0..3 points=raw050,fp100,fp130 report={}/report".format(
                arm, ",".join(gpu_ids), out / arm))
        print("P1 F3 variants: released by sprint1_lanes.sh after the full P0 barrier.")
        return 0
    if not args.report_only and not config.is_file():
        raise FileNotFoundError(config)
    out.mkdir(parents=True, exist_ok=True)
    with locked(out / ".scheduler.lock", nonblocking=True):
        if not args.report_only:
            receipt = out / "run_spec.json"
            spec = dict(seed=args.seed, bundle=str(bundle), config=config.read_text(encoding="utf-8"),
                        trainer_module=args.trainer, report_protocol="three_operating_points_v2")
            if receipt.exists() and json.loads(receipt.read_text(encoding="utf-8")) != spec:
                raise ValueError("Run specification differs. Use a new output directory.")
            write_text(receipt, json.dumps(spec, ensure_ascii=False))
        return dispatch(args, arms, gpu_ids, out, bundle, audit, merger, config)


def dispatch(args, arms, gpu_ids, out, bundle, audit, merger, config):
    pending = queue.Queue()
    for arm in arms:
        pending.put(arm)
    errors = []
    training_errors = []
    guard = threading.Lock()

    def controls(dest, arm):
        target = args.matched_out.resolve() / arm
        target.mkdir(parents=True, exist_ok=True)
        if not (target / "EVALUATED").exists() or not (target / "summary.csv").exists():
            cmd = [sys.executable, "-m", args.trainer, "--config", str(config),
                   "--task", "anchors", "--arm", "matched", "--source-arm", arm,
                   "--source-dir", str(dest), "--seed", str(args.seed), "--out", str(target)]
            env = os.environ.copy()
            env.update(SBX_BUNDLE=str(bundle), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
            with (target / "run.log").open("a", encoding="utf-8") as log:
                subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        if not (target / "EVALUATED").is_file() or not read_table(target / "summary.csv"):
            raise ValueError("Matched controls missing in {}".format(target))

    def fail(label, exc):
        msg = "{}: {}".format(label, exc)
        with guard:
            errors.append(msg)
        print("FAILED " + msg, file=sys.stderr, flush=True)

    def worker(device, cpu_pool):
        while True:
            try:
                arm = pending.get_nowait()
            except queue.Empty:
                return
            dest = out / arm
            dest.mkdir(parents=True, exist_ok=True)
            try:
                if not args.report_only:
                    for fold in range(4):
                        path = dest / ("fold" + str(fold))
                        path.mkdir(exist_ok=True)
                        marker = path / "TRAIN_OK"
                        if not marker.exists():
                            cmd = [sys.executable, "-m", args.trainer, "--config", str(config),
                                   "--task", "flagship", "--arm", arm, "--seed", str(args.seed),
                                   "--fold", str(fold), "--out", str(path)]
                            env = os.environ.copy()
                            env.update(SBX_BUNDLE=str(bundle), CUDA_VISIBLE_DEVICES=device)
                            lock = Path("/tmp") / ("specbridgex-{}-gpu-{}.lock".format(os.getuid(), device))
                            with locked(lock), (path / "train.log").open("a", encoding="utf-8") as log:
                                subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
                        merger.validate_fold(path, fold)
                        write_text(marker, "complete\n")
                def postprocess(target, name):
                    try:
                        existing = target / "report"
                        complete = (existing / "live_row.csv").is_file() and all(
                            (existing / point / "summary.csv").is_file() for point in POINTS)
                        if not complete or args.report_only:
                            score_arm(args, name, target, merger, audit)
                        else:
                            refresh_scoreboard(target.parent)
                        if args.matched_out is not None and not args.report_only:
                            from sbx_snapshot import publish
                            root = out.parent.parent
                            publish(root, name, [(target / "report").relative_to(root)])
                            controls(target, name)
                            matched = args.matched_out.resolve() / name
                            publish(root, "matched-" + name, [(matched / "summary.csv").relative_to(root),
                                                             (matched / "thresholds.csv").relative_to(root)])
                    except Exception as exc:
                        fail(name + " scores/controls", exc)
                cpu_pool.submit(postprocess, dest, arm)
            except Exception as exc:
                with guard:
                    training_errors.append(arm)
                fail(arm, exc)
                if len(gpu_ids) == 1:
                    return
    with ThreadPoolExecutor(max_workers=max(1, min(4, len(arms)))) as cpu_pool:
        with ThreadPoolExecutor(max_workers=len(gpu_ids)) as workers:
            list(workers.map(lambda dev: worker(dev, cpu_pool), gpu_ids))
        if not args.report_only and arms == list(ARMS) and not training_errors:
            write_text(out / "A_GPU_COMPLETE", "F1 F2 F3 F4: validated four folds\n")
        elif not args.report_only and training_errors:
            write_text(out / "A_GPU_FAILED", "\n".join(training_errors) + "\n")
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Folder containing dec07audit and dec7work")
    parser.add_argument("--config", type=Path, default=Path("configs/specbridgex_s1.yaml"))
    parser.add_argument("--out", type=Path, default=Path("runs/specbridgex_s1_final/A"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--trainer", default="specbridgex.run")
    parser.add_argument("--matched-out", type=Path, help="Score matched controls after each flagship publication")
    parser.add_argument("--report-variant", choices=["shared_kernel", "birth_off", "free_residual", "nmf24"])
    parser.add_argument("--variant-dir", type=Path, help="P1 arm directory containing fold0..fold3")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
