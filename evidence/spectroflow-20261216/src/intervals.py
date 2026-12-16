"""Recompute 95% paired F1 intervals for the ordinary, stress and external panels."""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / "tables" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as h:
        yield from csv.DictReader(h)


def main():
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    rng = np.random.default_rng(2026)
    internal = np.hstack([rng.integers(22, size=(10000, 22)) + k*22 for k in range(4)])
    bounds = defaultdict(list)
    for kind, source, contrast in [
            ("core", "species", "paired"),
            ("stress", "stress_species", "stress_paired"),
            ("external", "external_species", "external_paired")]:
        values = defaultdict(lambda: defaultdict(list))
        for r in rows(source):
            if kind == "core":
                if r["condition"] == "clean":
                    continue
                panel = "degraded"
            elif kind == "stress":
                if r["unit"] != "four_category":
                    continue
                panel = r["unit"]
            else:
                if r["wavelength"] != "0":
                    continue
                panel = r["cohort"]
            values[panel, r["model"]][r.get("fold", ""), r["species"]].append(float(r.get("f1", r.get("macro_f1"))))
        for r in rows(contrast):
            if r["metric"] not in ("f1", "macro_f1"):
                continue
            if kind == "external" and r["wavelength"] != "0":
                continue
            panel = r.get("condition", r.get("unit", r.get("cohort")))
            base = r.get("reference", r.get("control"))
            if (panel, base) not in values:
                continue
            a, b = values[panel, "SpectroFlow"], values[panel, base]
            assert a.keys() == b.keys()
            diff = np.array([np.mean(a[k]) - np.mean(b[k]) for k in sorted(a)])
            if kind == "external":
                rng = np.random.default_rng(2026)
                n = int(panel)
                assert len(diff) == n
                boot = np.concatenate([diff[rng.integers(n, size=(500, n))].mean(axis=1) for _ in range(20)])
            else:
                assert len(diff) == 88
                boot = diff[internal].mean(axis=1)
            actual = np.r_[diff.mean(), np.quantile(boot, [.025, .975])]
            names = ("difference", "lower", "upper") if kind == "core" else ("delta", "low", "high")
            error = np.max(abs(actual - [float(r[k]) for k in names]))
            assert error < 1e-10, (kind, panel, base, actual, error)
            bounds[kind].append(error)
        assert bounds[kind]
        print(kind, len(bounds[kind]), "paired F1 estimates and intervals. Max absolute error", max(bounds[kind]))


if __name__ == "__main__":
    main()
