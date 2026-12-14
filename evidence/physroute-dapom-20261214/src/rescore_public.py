"""Re-detect peaks on the internal releases and compare rebuilt paper tables.

Run with assertions enabled. Uses the adjacent public RPA target/mask archive,
original count ledgers for historical controls, and never writes into evidence.
"""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import pandas as pd

import cost
import domain
import fourstep
import inner_mechanisms
import official

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"


def read(path):
    return pd.read_csv(path, low_memory=False, float_precision="round_trip")


def verify_seals():
    files = json.loads((ROOT / "configs/SEALS.json").read_text("utf-8-sig"))["files"]
    expected = {f"sealed/f{f}_p{p}.npz" for f in range(4) for p in (130, 100)}
    assert set(files) == expected
    for name, digest in files.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def rescore(temp):
    out = temp / "tables"
    out.mkdir()
    (temp / "configs").mkdir()
    for log in (ROOT / "configs").glob("fit?_logs.json"):
        shutil.copyfile(log, temp / "configs" / log.name)
    shutil.copyfile(ROOT / "configs/SEALS.json", temp / "configs/SEALS.json")
    # Only the diagnostic inputs below are copied. No pre-scored official,
    # paired, four-step, manuscript or summary CSVs enter the output folder.
    inputs = set(TABLES.glob("inner_*.csv")) | {TABLES / "action_domain_views.csv"}
    for source in inputs:
        shutil.copyfile(source, out / source.name)
    inner_mechanisms.run(temp)
    domain.run(temp)
    rows = cost.collect()
    with (out / "cost.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    # RPA's locked Truth and fixed gallery are used for both score paths.
    official.T, official.K = out, temp / "configs"
    official.score(official._load_seals())
    from base import corpus, truth
    from physpec_bridge.geometry import segment_indices
    from types import SimpleNamespace
    data = fourstep._read_sealed(ROOT)
    results = fourstep._measure(data, SimpleNamespace(corpus=corpus, truth=truth), segment_indices)
    obs, decisions, scans, peaks, cases = results
    fourstep._outputs(temp, pd.DataFrame(obs), pd.DataFrame(decisions),
                      pd.DataFrame(scans), pd.DataFrame(peaks), fourstep._examples(cases))
    # The S evidence was just recomputed from the four ordered outputs.
    verdict = official.run()
    for name in ("s_evidence.json", "verdict.json"):
        expected = json.loads((ROOT / "configs" / name).read_text("utf-8-sig"))
        actual = json.loads((temp / "configs" / name).read_text("utf-8-sig"))
        assert actual == expected, name
    # The selection log belongs to the training-side check in replay.py.
    expected = {p.name for p in set(TABLES.glob("*.csv")) - inputs} - {"train_trials.csv"}
    produced = {p.name for p in out.glob("*.csv")} - {p.name for p in inputs}
    assert expected == produced, sorted(expected ^ produced)
    counts = {}
    for name in sorted(expected):
        old, new = read(TABLES / name), read(out / name)
        pd.testing.assert_frame_equal(old, new, check_dtype=False, check_exact=False,
                                      rtol=1e-10, atol=1e-12, obj=name)
        counts[name] = len(new)
    assert sum(s.startswith("Table") for s in counts) == 4
    return dict(verified=True, seals=8, official_views=1600,
                input_ledgers=sorted(x.name for x in inputs),
                recomputed=len(counts), rows=counts,
                source="Internal sealed spectra, archived RPA targets/masks and retrieval gallery. "
                       "Historical comparators and retrospective transfers use frozen ledgers.",
                decision=verdict["final_method"], passed={k: verdict[k] for k in "ABS"})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions.")
    verify_seals()
    with tempfile.TemporaryDirectory(prefix="check-dapom-", dir=Path.cwd()) as folder:
        print(json.dumps(rescore(Path(folder)), indent=2, allow_nan=False))
