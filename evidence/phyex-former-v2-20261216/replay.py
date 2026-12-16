"""Read-only CPU checks for the published PhyEx-Former v2 snapshot."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
TABLES = ROOT / "tables"


def verify_seal():
    records = json.loads((ROOT / "SEALS.json").read_text(encoding="utf8"))["sha256"]
    expected = {"sealed/pub%d_%d.npz" % (f, p) for f in range(4) for p in (0, 1)}
    assert expected <= {name.replace("\\", "/") for name in records}
    for name, digest in records.items():
        src = (ROOT / name.replace("\\", "/")).resolve()
        assert src.is_relative_to(ROOT)
        assert hashlib.sha256(src.read_bytes()).hexdigest() == digest, name
    return len(records)


def compare(folder, pattern):
    import pandas as pd
    counts = {}
    for file in sorted(folder.glob(pattern)):
        read = lambda path: pd.read_csv(path, float_precision="round_trip", keep_default_na=False,
                                        na_values=[""])
        actual, ref = read(file), read(TABLES / file.name)
        # Generated column order can depend on the Python set iteration order.
        pd.testing.assert_frame_equal(actual, ref, check_like=True, check_dtype=False,
                                      rtol=1e-10, atol=1e-12, check_exact=False, obj=file.name)
        counts[file.name] = len(actual)
    return counts


def from_spectra(tmp):
    import score
    import numpy as np
    from physical_route import repair

    original = ROOT.parent / "physroute-former-20261213/cache"
    checked = 0
    for _, _, key, a in score.jobs():
        z = score.read(ROOT / "cache" / key, ["idx", "orig_row", "risk", "first"])
        with np.load(original / key, allow_pickle=False) as old:
            ix, anchor = z["orig_row"], z["idx"]
            assert np.array_equal(old["neural"][ix], anchor)
            assert np.array_equal(old["risk"][ix, 0], z["risk"])
            for k in ("i", "c"):
                assert np.array_equal(old[k][ix], a[k])
            ys = old["ys"][ix]
            assert np.array_equal(ys[np.arange(len(ix)), anchor], a["R"])
            sig, fill, support = (old[k][ix, anchor] for k in ("sig", "fill", "support"))
            fixed = np.stack([repair(y, j, d, s, g, u)[0] for y, j, d, s, g, u in
                              zip(ys, anchor, z["risk"], sig, fill, support)])
            assert np.array_equal(fixed, a["P"]) and np.array_equal(fixed, z["first"]), key
            checked += len(ix)
    with redirect_stdout(io.StringIO()):
        queue = score.queues()
        views, peaks = score.score()
        score.summarize(queue, views, peaks)
    counts = compare(tmp, "*.csv")
    required = {"views.csv", "peaks.csv", "table1_performance.csv", "table2_paired.csv",
                "table3_edits.csv", "table4_review.csv"}
    assert required <= counts.keys()
    for n in ["full_precision.json", "verdict.json"]:
        ref, got = (json.loads((d / n).read_text(encoding="utf8")) for d in [TABLES, tmp])
        compare_json(got, ref)
    return dict(repaired_or_retained_rows=checked, table_rows=counts, matched_csv=len(counts),
                matched_json=["full_precision.json", "verdict.json"], grade_A=got["A"], grade_B=got["B"])


def compare_json(a, b):
    import math
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare_json(a[k], b[k])
    elif isinstance(a, float):
        assert math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-10), (a, b)
    else:
        assert a == b, (a, b)


def draw(tmp, out):
    import plot
    import numpy as np
    from PIL import Image
    for name in ["views", "peaks", "table1_performance", "by_fold", "funnel", "table4_review"]:
        shutil.copyfile(TABLES / (name + ".csv"), tmp / (name + ".csv"))
    if out:
        plot.OUT = Path(out).resolve()
        plot.OUT.mkdir(parents=True, exist_ok=False)
    plot.architecture()
    plot.effects()
    plot.examples()
    plot.flow()
    counts = compare(tmp, "fig*.csv")
    assert len(counts) == 6
    rgb = {}
    for path in sorted(plot.OUT.glob("*.png")):
        with Image.open(path) as actual, Image.open(ROOT / "figures" / path.name) as expected:
            rgb[path.name] = np.array_equal(np.asarray(actual.convert("RGB")), np.asarray(expected.convert("RGB")))
    assert len(rgb) == 4
    return dict(matched_figure_data=counts, equal_RGB_on_this_host=rgb)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python with assertions on.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["spectra", "figures"])
    parser.add_argument("--out", help="Optional new directory for regenerated figures")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="phyex-", dir=Path.cwd()) as scratch:
        tmp = Path(scratch) / "tables"
        tmp.mkdir()
        os.environ["PHYEX_REPLAY_TABLES"] = str(tmp)
        os.environ["MPLCONFIGDIR"] = str(tmp.parent / "mpl")
        report = {"mode": args.mode, "sealed_files_verified": verify_seal()}
        report.update(from_spectra(tmp) if args.mode == "spectra" else draw(tmp, args.out))
        print(json.dumps(report, indent=2))
