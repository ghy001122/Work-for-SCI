"""Recompute four prespecified Table 4 contrasts from the selected species rows.

Run with Python 3 and NumPy. This checks species aggregation and paired intervals.
The frozen observation-level and original-spectrum replays are linked in SOURCES.md.
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "table4"


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(rows, **filters):
    selected = [row for row in rows if all(row[k] == v for k, v in filters.items())]
    require(len(selected) == 1, f"Ambiguous or missing reference {filters}")
    return selected[0]


def compare(key, rows, ref, count, level):
    rows = sorted(rows, key=lambda row: row["species"])
    require(len(rows) == len({r["species"] for r in rows}) == count, key)
    require(int(ref["scored_species"]) == count, key)
    require(float(ref["ci_level"]) == level, key)
    require(int(ref["bootstrap_replicates"]) == 10000, key)
    left, right, stored = np.array([
        [float(r[k]) for k in ("left_value", "right_value", "delta")] for r in rows
    ]).T
    diff = left - right
    require(np.isfinite(diff).all(), key)
    np.testing.assert_allclose(diff, stored, rtol=0, atol=2e-12)
    rng = np.random.default_rng(2026)
    draws = np.concatenate([
        diff[rng.integers(0, count, (200, count))].mean(axis=1) for _ in range(50)
    ])
    low, high = np.percentile(draws, [50 * (1 - level), 50 * (1 + level)])
    observed = [left.mean(), right.mean(), diff.mean(), low, high]
    expected = [float(ref[k]) for k in ("left_mean", "right_mean", "delta", "lower", "upper")]
    np.testing.assert_allclose(observed, expected, atol=2e-11, rtol=0, err_msg=key)
    for sign, kind in [(1, "positive"), (0, "zero"), (-1, "negative")]:
        require((np.sign(diff) == sign).sum() == int(ref[kind + "_species"]), key)
    print(f"{key:12}  species={count:3}  delta={diff.mean():+.8f}  "
          f"{100 * level:g}% CI [{low:+.8f}, {high:+.8f}]")


def main():
    species = read("key_species.csv")
    absolute = read("Table4A.csv")
    pairs = read("Table4A_paired.csv")
    correction = read("Table4B.csv")
    require(tuple(map(len, [species, absolute, pairs, correction])) == (640, 240, 16, 120),
            "Unexpected source table length")
    for baseline in ["B", "B_G"]:
        key = "f1_vs_" + baseline
        ref = unique(pairs, family="primary", point="fp130", readout="direct",
                     quality_scope="all", wavelength_scope="union", left_role="locked_simple",
                     right_role=baseline, endpoint="macro_peak_f1")
        compare(key, [r for r in species if r["contrast"] == key], ref, 303, 0.975)
    for wave, count in [("780", 21), ("785", 13)]:
        key = "height_" + wave
        ref = unique(correction, point="fp130", quality_scope="all", role="locked_simple",
                     wavelength_nm=wave, endpoint="height_error",
                     left_readout="placzek", right_readout="direct")
        compare(key, [r for r in species if r["contrast"] == key], ref, count, 0.95)
    print("PASS: four species-level contrasts and intervals match the published tables.")


if __name__ == "__main__":
    main()
